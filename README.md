# Customer Churn Prediction (SQL + ML + SHAP + Tableau + Streamlit)

An end-to-end, production-structured data science project predicting telecommunications customer churn using **SQLite**, **Scikit-learn**, **XGBoost**, **SHAP**, **Streamlit**, and a **Tableau-ready** scored export.

---

## 1. Problem Statement
Customer acquisition costs significantly more than retention. Identifying customers at high risk of churning—and understanding *why* they churn—enables telecom retention teams to target proactive offers (e.g., contract upgrades, tech support bundles, or billing incentives) before revenue is lost.

---

## 2. Dataset
- **Source:** IBM Telco Customer Churn (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Size:** 7,043 customer records, 21 columns (demographics, account tenure, subscribed services, contract/billing details, and `Churn` target).
- **Target Distribution:** 5,174 retained (`No`, 73.46%) vs. 1,869 churned (`Yes`, 26.54%).

---

## 3. Approach
1. **SQL Analytics (`sql/queries.sql`, `src/data_loader.py`):**
   - Loads the raw CSV into a local SQLite database (`data/processed/telco_churn.db`) and executes 6 business queries covering contract type, tenure buckets, payment methods, monthly charges, top services among churned users, and revenue lost to churn.
2. **Data Cleaning & Preprocessing (`src/preprocessing.py`):**
   - Strips whitespace and coerces `TotalCharges` to numeric (setting `tenure == 0` blanks to `0.0` and imputing any remaining missing values with the median).
   - Removes duplicate records and drops `customerID` prior to modeling.
   - Applies `StandardScaler` to numeric features (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`) and `OneHotEncoder(handle_unknown="ignore")` to categorical features inside a `ColumnTransformer`.
3. **Class Imbalance Handling (`class_weight` vs. SMOTE):**
   - **Choice:** Class weighting (`class_weight="balanced"` for Logistic Regression and Random Forest, `compute_sample_weight("balanced", ...)` for Gradient Boosting, and `scale_pos_weight` for XGBoost) instead of SMOTE.
   - **Justification:** Class weighting penalizes minority-class errors directly inside the loss function without synthesizing artificial records in high-dimensional one-hot encoded feature space, avoids synthetic data leakage across cross-validation folds, and keeps the scikit-learn inference pipeline self-contained.
4. **Model Training, Comparison & Tuning (`src/train.py`, `src/evaluate.py`):**
   - Stratified 80/20 train/test split (`random_state=42`) and 5-fold `StratifiedKFold` cross-validation (`random_state=42`).
   - Compares **Logistic Regression**, **Random Forest**, **Gradient Boosting**, and **XGBoost**.
   - Performs `RandomizedSearchCV` (`n_iter=20`, scoring `roc_auc`) on the top CV model and saves the tuned pipeline with `joblib` to `models/best_model.joblib`.
5. **Explainability & BI Export:**
   - Generates `reports/shap_summary.png` and `reports/top_10_feature_importances.png`.
   - Exports `tableau/churn_predictions.csv` with customer features, `churn_probability`, `churn_prediction`, and `risk_segment` (`Low` < 0.35, `Medium` 0.35–0.65, `High` >= 0.65).

---

## 4. Results

### SQL Business Insights (Observed)
- **Monthly Revenue Lost to Churn:** \$139,130.85/month (\$1,669,570.20 annualized across 1,869 churned customers).
- **Contract Type Churn Rate:** Month-to-month (**42.71%**) vs. One year (**11.27%**) vs. Two year (**2.83%**).
- **Tenure Bucket Churn Rate:** 0–12 Months (**47.44%**) vs. 49+ Months (**9.51%**).
- **Payment Method Churn Rate:** Electronic check (**45.29%**) vs. Credit card automatic (**15.24%**).
- **Average Monthly Charges:** Churned (**\$74.44**) vs. Retained (**\$61.27**).

### Model Comparison (5-Fold Stratified CV & Holdout Test Set)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | 0.7510 | 0.5205 | 0.7873 | 0.6266 | **0.8478** | 0.7466 | 0.5147 | 0.7941 | 0.6246 | **0.8434** |
| **XGBoost** | 0.7577 | 0.5295 | 0.7860 | 0.6326 | 0.8469 | 0.7551 | 0.5255 | 0.7995 | 0.6341 | 0.8430 |
| **Logistic Regression** | 0.7485 | 0.5169 | 0.8013 | 0.6283 | 0.8460 | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 |
| **Random Forest** | 0.7749 | 0.5669 | 0.6421 | 0.6020 | 0.8223 | 0.7700 | 0.5590 | 0.6337 | 0.5940 | 0.8225 |

### Tuned Best Model (`Gradient Boosting` via `RandomizedSearchCV`)
- **Best Parameters:** `subsample=0.9`, `n_estimators=100`, `max_depth=2`, `learning_rate=0.1`
- **Best 5-Fold CV ROC-AUC:** `0.8500`
- **Holdout Test Metrics:** Accuracy = `0.7424`, Precision = `0.5096`, Recall = `0.7834`, F1 = `0.6175`, ROC-AUC = `0.8440`

---

## 5. Screenshots & Visuals
- **SHAP Summary Plot:** `reports/shap_summary.png`
- **Top 10 Feature Importances:** `reports/top_10_feature_importances.png`
- **Streamlit App:** *(Add screenshot placeholder here after launching `streamlit run app/streamlit_app.py`)*
- **Tableau Dashboard:** *(Add screenshot placeholder here after connecting `tableau/churn_predictions.csv` in Tableau)*

---

## 6. How to Run

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run SQLite analytics, model training, tuning, SHAP plots, and Tableau export
python src/train.py

# 3. Run unit tests
pytest

# 4. Launch the interactive Streamlit app
streamlit run app/streamlit_app.py
```

---

## 7. Limitations
- **Static Snapshot:** The dataset represents a point-in-time snapshot without temporal customer interaction logs, support ticket sentiment, or usage trend deltas.
- **Precision-Recall Trade-off:** Optimizing for class-balanced recall (78.34%) increases false positives (Precision: 50.96%); retention campaigns should calibrate probability thresholds (`Low`/`Medium`/`High`) to campaign ROI.
- **Generalizability:** Trained on a single telecom carrier's historical customer base; retraining and threshold recalibration are required before applying to other regions or industries.
