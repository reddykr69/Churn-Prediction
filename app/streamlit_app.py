"""Streamlit web application for interactive Telco Customer Churn prediction."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_model, predict_single

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_cached_model():
    """Load and cache the trained churn prediction pipeline."""
    return load_model()


def main() -> None:
    """Render the Streamlit customer churn prediction interface."""
    st.title("📊 Telco Customer Churn Prediction")
    st.markdown(
        "Enter customer account and service details to estimate churn probability "
        "and risk segment (**Low**, **Medium**, or **High**)."
    )

    try:
        model = get_cached_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Demographics & Account")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
            senior_citizen = 1 if senior_label == "Yes" else 0
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

        with col2:
            st.subheader("Phone & Internet Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["Fiber optic", "DSL", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )

        with col3:
            st.subheader("Support, Streaming & Billing")
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]
            )
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=15000.0,
                value=float(round(monthly_charges * max(tenure, 1), 2)),
                step=10.0,
            )

        submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

    if submitted:
        customer_payload: dict[str, Any] = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        result = predict_single(customer_payload, model=model)
        prob = result["churn_probability"]
        risk = result["risk_segment"]

        st.divider()
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Churn Probability", f"{prob * 100:.2f}%")
        res_col2.metric("Predicted Class", "Churn" if result["churn_prediction"] == 1 else "Retain")
        res_col3.metric("Risk Segment", risk)

        if risk == "High":
            st.error("High churn risk: prioritize proactive retention outreach.")
        elif risk == "Medium":
            st.warning("Medium churn risk: consider targeted engagement or contract incentives.")
        else:
            st.success("Low churn risk: customer profile indicates strong retention likelihood.")


if __name__ == "__main__":
    main()
