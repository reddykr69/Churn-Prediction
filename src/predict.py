"""Inference utilities for Customer Churn Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import ID_COL, TARGET_COL, clean_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


def assign_risk_segment(probability: float) -> str:
    """Map a churn probability in ``[0, 1]`` to a risk segment.

    Args:
        probability: Predicted probability of churn.

    Returns:
        ``"Low"``, ``"Medium"``, or ``"High"``.
    """
    if probability < 0.35:
        return "Low"
    if probability < 0.65:
        return "Medium"
    return "High"


def load_model(model_path: Optional[Path] = None) -> Pipeline:
    """Load a persisted scikit-learn Pipeline from disk.

    Args:
        model_path: Optional path to the joblib model file.

    Returns:
        Loaded scikit-learn Pipeline.

    Raises:
        FileNotFoundError: If the model artifact does not exist.
    """
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run 'python src/train.py' first."
        )
    return joblib.load(path)


def predict_batch(
    df: pd.DataFrame,
    model_path: Optional[Path] = None,
    model: Optional[Pipeline] = None,
) -> pd.DataFrame:
    """Generate churn probabilities and risk segments for a batch DataFrame.

    Args:
        df: Input DataFrame with customer feature columns.
        model_path: Optional path to the joblib model file.
        model: Optional pre-loaded Pipeline instance.

    Returns:
        Copy of ``df`` with ``churn_probability``, ``churn_prediction``,
        and ``risk_segment`` columns appended.
    """
    loaded_model = model if model is not None else load_model(model_path)
    cleaned = clean_data(df)
    drop_cols = [col for col in (ID_COL, TARGET_COL) if col in cleaned.columns]
    X = cleaned.drop(columns=drop_cols)

    probabilities = loaded_model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    output = df.copy().reset_index(drop=True)
    output["churn_probability"] = probabilities.round(4)
    output["churn_prediction"] = predictions
    output["risk_segment"] = [assign_risk_segment(float(p)) for p in probabilities]
    return output


def predict_single(
    customer_data: dict[str, Any],
    model_path: Optional[Path] = None,
    model: Optional[Pipeline] = None,
) -> dict[str, Any]:
    """Predict churn probability and risk segment for a single customer.

    Args:
        customer_data: Dictionary mapping feature names to customer values.
        model_path: Optional path to the joblib model file.
        model: Optional pre-loaded Pipeline instance.

    Returns:
        Dictionary with ``churn_probability``, ``churn_prediction``, and
        ``risk_segment``.
    """
    df = pd.DataFrame([customer_data])
    scored = predict_batch(df, model_path=model_path, model=model)
    row = scored.iloc[0]
    return {
        "churn_probability": float(row["churn_probability"]),
        "churn_prediction": int(row["churn_prediction"]),
        "risk_segment": str(row["risk_segment"]),
    }
