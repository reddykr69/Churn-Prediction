"""Model evaluation metrics, comparison tables, and SHAP/feature importance plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute standard binary classification metrics.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        y_prob: Predicted positive-class probabilities.

    Returns:
        Dictionary with Accuracy, Precision, Recall, F1, and ROC-AUC.
    """
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
    }


def evaluate_model_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    use_sample_weight: bool = False,
) -> dict[str, float]:
    """Evaluate a pipeline with stratified k-fold cross-validation.

    Args:
        pipeline: Scikit-learn Pipeline with ``preprocessor`` and ``classifier``.
        X: Training features.
        y: Training binary labels.
        cv: StratifiedKFold splitter.
        use_sample_weight: Whether to pass balanced sample weights to the classifier.

    Returns:
        Mean CV metrics across all folds.
    """
    fold_metrics: list[dict[str, float]] = []

    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        est = clone(pipeline)
        if use_sample_weight:
            weights = compute_sample_weight(class_weight="balanced", y=y_tr)
            est.fit(X_tr, y_tr, classifier__sample_weight=weights)
        else:
            est.fit(X_tr, y_tr)

        y_pred = est.predict(X_val)
        y_prob = est.predict_proba(X_val)[:, 1]
        fold_metrics.append(compute_classification_metrics(y_val, y_pred, y_prob))

    return {
        metric: float(np.mean([m[metric] for m in fold_metrics]))
        for metric in fold_metrics[0]
    }


def _extract_feature_importances(
    classifier: Any, feature_names: np.ndarray
) -> pd.Series:
    """Extract feature importance scores from a fitted classifier."""
    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        importances = np.abs(np.asarray(classifier.coef_, dtype=float)).ravel()
    else:
        raise AttributeError(
            f"Classifier {type(classifier).__name__} has neither "
            "'feature_importances_' nor 'coef_'."
        )
    return pd.Series(importances, index=feature_names).sort_values(ascending=False)


def save_feature_importance_plot(
    pipeline: Pipeline,
    output_path: Path,
    top_n: int = 10,
) -> Path:
    """Plot and save the top-N feature importances for a fitted pipeline.

    Args:
        pipeline: Fitted Pipeline containing ``preprocessor`` and ``classifier``.
        output_path: Destination image path.
        top_n: Number of top features to display.

    Returns:
        Path to the saved PNG file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    importances = _extract_feature_importances(classifier, feature_names)
    top_features = importances.head(top_n).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    top_features.plot(kind="barh", ax=ax, color="#2b6cb0")
    ax.set_title(f"Top {top_n} Feature Importances ({type(classifier).__name__})")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_shap_summary_plot(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Compute SHAP values and save a SHAP summary plot.

    Args:
        pipeline: Fitted Pipeline containing ``preprocessor`` and ``classifier``.
        X_sample: Feature DataFrame sample to explain.
        output_path: Destination image path.

    Returns:
        Path to the saved PNG file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample)
    feature_names = preprocessor.get_feature_names_out()
    X_df = pd.DataFrame(X_transformed, columns=feature_names)

    model_name = type(classifier).__name__.lower()
    if any(k in model_name for k in ("forest", "boosting", "xgb", "tree")):
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_df)
    elif "logistic" in model_name:
        explainer = shap.LinearExplainer(classifier, X_df)
        shap_values = explainer.shap_values(X_df)
    else:
        explainer = shap.Explainer(classifier, X_df)
        shap_values = explainer(X_df).values

    # Normalize binary classification SHAP shapes across model families/versions.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_df, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path
