"""End-to-end training, SQL analytics, model comparison, tuning, and export."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_raw_data, load_to_sqlite, run_sql_queries
from src.evaluate import (
    compute_classification_metrics,
    evaluate_model_cv,
    save_feature_importance_plot,
    save_shap_summary_plot,
)
from src.predict import predict_batch
from src.preprocessing import (
    RANDOM_STATE,
    build_preprocessor,
    clean_data,
    split_features_target,
)


def _get_param_distributions(model_name: str) -> dict[str, list[Any]]:
    """Return RandomizedSearchCV hyperparameter distributions for a model family."""
    grids: dict[str, dict[str, list[Any]]] = {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
        "Random Forest": {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__max_depth": [6, 10, 14, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
        "Gradient Boosting": {
            "classifier__n_estimators": [100, 150, 200, 300],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__max_depth": [2, 3, 4, 5],
            "classifier__subsample": [0.8, 0.9, 1.0],
        },
        "XGBoost": {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__subsample": [0.8, 0.9, 1.0],
            "classifier__colsample_bytree": [0.7, 0.85, 1.0],
        },
    }
    return grids[model_name]


def main() -> None:
    """Run the complete SQL analytics, ML training, tuning, and export pipeline."""
    # 1. Load dataset & run SQLite analytics
    raw_df = load_raw_data()
    db_path = load_to_sqlite(raw_df)
    print(f"Loaded {len(raw_df)} raw rows into SQLite: {db_path}")
    run_sql_queries(db_path=db_path, print_results=True)

    # 2. Clean data and split
    cleaned_df = clean_data(raw_df)
    processed_csv = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
    processed_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_csv, index=False)

    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 3. Define 4 models with class imbalance handling
    models: dict[str, tuple[Any, bool]] = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            True,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
    }

    comparison_rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, (classifier, use_sample_weight) in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )

        cv_metrics = evaluate_model_cv(
            pipeline, X_train, y_train, cv=cv, use_sample_weight=use_sample_weight
        )

        if use_sample_weight:
            weights = compute_sample_weight(class_weight="balanced", y=y_train)
            pipeline.fit(X_train, y_train, classifier__sample_weight=weights)
        else:
            pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_classification_metrics(y_test, y_pred, y_prob)

        fitted_pipelines[name] = pipeline
        comparison_rows.append(
            {
                "Model": name,
                "CV_Accuracy": round(cv_metrics["Accuracy"], 4),
                "CV_Precision": round(cv_metrics["Precision"], 4),
                "CV_Recall": round(cv_metrics["Recall"], 4),
                "CV_F1": round(cv_metrics["F1"], 4),
                "CV_ROC_AUC": round(cv_metrics["ROC-AUC"], 4),
                "Test_Accuracy": round(test_metrics["Accuracy"], 4),
                "Test_Precision": round(test_metrics["Precision"], 4),
                "Test_Recall": round(test_metrics["Recall"], 4),
                "Test_F1": round(test_metrics["F1"], 4),
                "Test_ROC_AUC": round(test_metrics["ROC-AUC"], 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by="CV_ROC_AUC", ascending=False
    )
    print("\n=== Model Comparison (5-Fold Stratified CV & Holdout Test) ===")
    print(comparison_df.to_string(index=False))

    # 4. Hyperparameter tuning on best model
    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_base_pipeline = fitted_pipelines[best_model_name]
    _, best_uses_sample_weight = models[best_model_name]

    param_dist = _get_param_distributions(best_model_name)
    search = RandomizedSearchCV(
        estimator=best_base_pipeline,
        param_distributions=param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )

    if best_uses_sample_weight:
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
        search.fit(X_train, y_train, classifier__sample_weight=weights)
    else:
        search.fit(X_train, y_train)

    tuned_pipeline: Pipeline = search.best_estimator_
    tuned_pred = tuned_pipeline.predict(X_test)
    tuned_prob = tuned_pipeline.predict_proba(X_test)[:, 1]
    tuned_test_metrics = compute_classification_metrics(
        y_test, tuned_pred, tuned_prob
    )

    print(f"\n=== Best Model Tuned: {best_model_name} ===")
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Best Params: {search.best_params_}")
    print(
        "Tuned Test Metrics: "
        + ", ".join(f"{k}={v:.4f}" for k, v in tuned_test_metrics.items())
    )

    # 5. Explainability plots
    reports_dir = PROJECT_ROOT / "reports"
    fi_path = save_feature_importance_plot(
        tuned_pipeline, reports_dir / "top_10_feature_importances.png", top_n=10
    )
    shap_sample = X_test.sample(
        n=min(500, len(X_test)), random_state=RANDOM_STATE
    )
    shap_path = save_shap_summary_plot(
        tuned_pipeline, shap_sample, reports_dir / "shap_summary.png"
    )
    print(f"Saved feature importances to {fi_path}")
    print(f"Saved SHAP summary plot to {shap_path}")

    # 6. Persist best model and metrics
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "best_model.joblib"
    joblib.dump(tuned_pipeline, model_path)

    metrics_payload = {
        "best_model": best_model_name,
        "best_params": search.best_params_,
        "best_cv_roc_auc": round(float(search.best_score_), 4),
        "tuned_test_metrics": {
            k: round(v, 4) for k, v in tuned_test_metrics.items()
        },
        "comparison": comparison_rows,
    }
    (models_dir / "model_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(f"Saved tuned model to {model_path}")

    # 7. Export Tableau-ready predictions CSV
    tableau_dir = PROJECT_ROOT / "tableau"
    tableau_dir.mkdir(parents=True, exist_ok=True)
    tableau_df = predict_batch(raw_df.drop_duplicates().reset_index(drop=True), model=tuned_pipeline)
    tableau_path = tableau_dir / "churn_predictions.csv"
    tableau_df.to_csv(tableau_path, index=False)
    print(f"Exported Tableau predictions ({len(tableau_df)} rows) to {tableau_path}")


if __name__ == "__main__":
    main()
