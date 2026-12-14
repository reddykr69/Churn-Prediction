"""Unit tests for prediction and risk segmentation functions."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.predict import assign_risk_segment, predict_batch, predict_single
from src.preprocessing import build_preprocessor


def _fit_dummy_pipeline() -> Pipeline:
    """Fit a lightweight pipeline on synthetic Telco-shaped records."""
    rows = [
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 89.5,
            "TotalCharges": "89.5",
        },
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 60,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 55.0,
            "TotalCharges": "3300.0",
        },
    ]
    X = pd.DataFrame(rows)
    y = pd.Series([1, 0])
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def test_assign_risk_segment_thresholds() -> None:
    """Risk segmentation should map probabilities to Low, Medium, High."""
    assert assign_risk_segment(0.10) == "Low"
    assert assign_risk_segment(0.35) == "Medium"
    assert assign_risk_segment(0.64) == "Medium"
    assert assign_risk_segment(0.65) == "High"


def test_predict_single_returns_valid_probability_and_segment() -> None:
    """predict_single should return bounded probability, binary class, and segment."""
    model = _fit_dummy_pipeline()
    customer = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.0,
        "TotalCharges": " ",
    }
    result = predict_single(customer, model=model)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["churn_prediction"] in (0, 1)
    assert result["risk_segment"] in ("Low", "Medium", "High")


def test_predict_batch_appends_expected_columns() -> None:
    """predict_batch should append probability, prediction, and risk_segment."""
    model = _fit_dummy_pipeline()
    df = pd.DataFrame(
        [
            {
                "customerID": "1001-X",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 48,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 50.0,
                "TotalCharges": "2400.0",
            }
        ]
    )
    scored = predict_batch(df, model=model)
    assert {"churn_probability", "churn_prediction", "risk_segment"}.issubset(
        scored.columns
    )
    assert len(scored) == 1
