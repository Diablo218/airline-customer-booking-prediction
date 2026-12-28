"""Leakage-free classification pipeline for airline booking completion prediction."""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "num_passengers",
    "purchase_lead",
    "length_of_stay",
    "flight_hour",
    "flight_duration",
    "wants_extra_baggage",
    "wants_preferred_seat",
    "wants_in_flight_meals",
]
CATEGORICAL_FEATURES = ["sales_channel", "trip_type", "flight_day", "booking_origin", "route"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CAP_COLUMNS = ["purchase_lead", "length_of_stay"]


class QuantileCapper(BaseEstimator, TransformerMixin):
    """Fit upper quantile caps strictly on training data and clip extreme values at transform time."""

    def __init__(self, columns: list[str] | tuple[str, ...] = ("purchase_lead", "length_of_stay"), quantile: float = 0.995):
        self.columns = tuple(columns)
        self.quantile = float(quantile)

    def fit(self, X: pd.DataFrame, y=None):
        self.caps_ = {}
        for col in self.columns:
            if col in X.columns:
                self.caps_[col] = float(pd.Series(X[col]).quantile(self.quantile))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        for col, cap_val in self.caps_.items():
            if col in X_out.columns:
                X_out[col] = np.minimum(X_out[col].to_numpy(dtype=float), cap_val)
        return X_out


def group_feature_importance(all_feature_names: list[str], importances: np.ndarray) -> pd.DataFrame:
    """Aggregate one-hot encoded feature importances back to original input features."""
    rows: dict[str, float] = {}
    for name, imp in zip(all_feature_names, importances):
        base = name
        for cat in CATEGORICAL_FEATURES:
            if name.startswith(f"{cat}_"):
                base = cat
                break
        rows[base] = rows.get(base, 0.0) + float(imp)
    return (
        pd.DataFrame({"feature": list(rows.keys()), "importance": list(rows.values())})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )


def train_booking_classifier(df: pd.DataFrame, model_save_dir: str | None = None) -> dict:
    """Train leakage-free RandomForestClassifier (QuantileCapper + OneHotEncoder inside Pipeline)."""
    X = df[FEATURE_COLS].copy()
    y = df["booking_complete"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("capper", QuantileCapper(columns=CAP_COLUMNS, quantile=0.995)),
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    report = classification_report(y_test, y_pred, output_dict=True)
    baseline_acc = float(1.0 - y_test.mean())

    fitted_pre = pipeline.named_steps["preprocessor"]
    cat_names = fitted_pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = NUMERIC_FEATURES + cat_names
    clf = pipeline.named_steps["model"]
    caps = pipeline.named_steps["capper"].caps_

    detail_df = (
        pd.DataFrame({"feature": all_feature_names, "importance": clf.feature_importances_})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )
    feat_imp_df = group_feature_importance(all_feature_names, clf.feature_importances_)

    # Error analysis: breakdown of False Positives and False Negatives
    eval_df = X_test.copy()
    eval_df["actual"] = y_test.values
    eval_df["pred"] = y_pred
    eval_df["prob"] = y_prob
    fn_df = eval_df[(eval_df["actual"] == 1) & (eval_df["pred"] == 0)]
    fp_df = eval_df[(eval_df["actual"] == 0) & (eval_df["pred"] == 1)]

    metrics = {
        "accuracy": round(float(acc), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "precision_complete": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall_complete": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_complete": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "baseline_accuracy": round(baseline_acc, 4),
        "positive_rate": round(float(y.mean()), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "confusion_matrix": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "train_quantile_caps": {k: round(v, 2) for k, v in caps.items()},
        "leakage_free": True,
        "class_weight": "balanced",
        "features_used": FEATURE_COLS,
        "error_analysis": {
            "fn_count": int(len(fn_df)),
            "fp_count": int(len(fp_df)),
            "fn_mean_prob": round(float(fn_df["prob"].mean()), 3) if len(fn_df) else 0.0,
            "fp_mean_prob": round(float(fp_df["prob"].mean()), 3) if len(fp_df) else 0.0,
            "top_fp_origins": fp_df["booking_origin"].value_counts().head(5).to_dict(),
            "top_fn_origins": fn_df["booking_origin"].value_counts().head(5).to_dict(),
        },
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)

    if model_save_dir:
        os.makedirs(model_save_dir, exist_ok=True)
        joblib.dump(pipeline, os.path.join(model_save_dir, "rf_booking_pipeline.joblib"), compress=3)
        feat_imp_df.to_csv(os.path.join(model_save_dir, "feature_importance.csv"), index=False)
        detail_df.head(50).to_csv(os.path.join(model_save_dir, "feature_importance_detail.csv"), index=False)
        with open(os.path.join(model_save_dir, "model_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

    return {
        "pipeline": pipeline,
        "feature_names": all_feature_names,
        "feature_importance": feat_imp_df,
        "feature_importance_detail": detail_df,
        "accuracy": metrics["accuracy"],
        "roc_auc": metrics["roc_auc"],
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "curves": {"fpr": fpr, "tpr": tpr, "precision": prec_c, "recall": rec_c},
    }


def predict_single_booking(pipeline: Pipeline, input_dict: dict) -> dict:
    """Predict booking completion probability using the serialized leakage-free Pipeline."""
    input_df = pd.DataFrame([input_dict])[FEATURE_COLS]
    prob_complete = float(pipeline.predict_proba(input_df)[0, 1])
    pred_label = int(pipeline.predict(input_df)[0])
    return {
        "prediction": pred_label,
        "probability_complete": prob_complete,
        "probability_percent": round(prob_complete * 100.0, 2),
    }
