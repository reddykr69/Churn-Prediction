"""Unit tests for data cleaning and preprocessing functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_data,
    split_features_target,
)


def _sample_raw_df() -> pd.DataFrame:
    """Create a small representative Telco dataset fixture."""
    row_a = {
        "customerID": "0001-A",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 45.5,
        "TotalCharges": " ",
        "Churn": "No",
    }
    row_b = {
        **row_a,
        "customerID": "0002-B",
        "tenure": 24,
        "TotalCharges": "1092.0",
        "Churn": "Yes",
    }
    # Include an exact duplicate of row_b
    return pd.DataFrame([row_a, row_b, row_b])


def test_clean_data_fixes_total_charges_blanks() -> None:
    """Blank TotalCharges with tenure=0 should be coerced to numeric 0.0."""
    raw = _sample_raw_df()
    cleaned = clean_data(raw)
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[cleaned["customerID"] == "0001-A", "TotalCharges"].iloc[0] == 0.0


def test_clean_data_removes_duplicates_and_encodes_target() -> None:
    """Duplicate rows should be dropped and Churn mapped to 0/1."""
    raw = _sample_raw_df()
    cleaned = clean_data(raw)
    assert len(cleaned) == 2
    assert set(cleaned["Churn"].unique()) == {0, 1}


def test_split_features_target_excludes_id_and_target() -> None:
    """Feature matrix X should exclude customerID and Churn."""
    cleaned = clean_data(_sample_raw_df())
    X, y = split_features_target(cleaned)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert len(X) == len(y) == 2


def test_preprocessor_transforms_expected_shape_without_nans() -> None:
    """ColumnTransformer should produce finite numeric array with expected columns."""
    cleaned = clean_data(_sample_raw_df())
    X, _ = split_features_target(cleaned)
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == 2
    assert transformed.shape[1] >= len(NUMERIC_FEATURES)
    assert not np.isnan(transformed).any()
