"""Data cleaning, feature engineering, and preprocessing pipeline."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE: int = 42
TARGET_COL: str = "Churn"
ID_COL: str = "customerID"

NUMERIC_FEATURES: list[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco Customer Churn data.

    Handles blank strings in ``TotalCharges``, removes duplicate records,
    enforces numeric types, and encodes ``Churn`` as binary ``0``/``1`` when present.

    Args:
        df: Raw Telco Customer Churn DataFrame.

    Returns:
        Cleaned copy of the DataFrame.
    """
    cleaned = df.copy()

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = (
            cleaned["TotalCharges"]
            .astype(str)
            .str.strip()
            .replace("", np.nan)
        )
        cleaned["TotalCharges"] = pd.to_numeric(
            cleaned["TotalCharges"], errors="coerce"
        )
        # In the Telco dataset, blank TotalCharges occur when tenure == 0.
        if "tenure" in cleaned.columns:
            zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
            cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0
        median_total = cleaned["TotalCharges"].median()
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(
            0.0 if pd.isna(median_total) else median_total
        )

    for col in ("SeniorCitizen", "tenure", "MonthlyCharges"):
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if TARGET_COL in cleaned.columns and not pd.api.types.is_numeric_dtype(
        cleaned[TARGET_COL]
    ):
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(str).str.strip().map(
            {"Yes": 1, "No": 0}
        )

    return cleaned


def split_features_target(
    df: pd.DataFrame, target_col: str = TARGET_COL
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix ``X`` and binary target ``y``.

    Args:
        df: Cleaned DataFrame containing features and target.
        target_col: Name of the target column.

    Returns:
        Tuple of ``(X, y)``.
    """
    drop_cols = [col for col in (ID_COL, target_col) if col in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_col].astype(int)
    return X, y


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features.

    Args:
        numeric_features: List of numeric column names.
        categorical_features: List of categorical column names.

    Returns:
        Unfitted ``ColumnTransformer`` instance.
    """
    num_cols = numeric_features if numeric_features is not None else NUMERIC_FEATURES
    cat_cols = (
        categorical_features
        if categorical_features is not None
        else CATEGORICAL_FEATURES
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
