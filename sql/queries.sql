-- 1. Churn Rate by Contract Type
SELECT
    Contract,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM telco_churn
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- 2. Churn Rate by Tenure Bucket
SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE '49+ Months'
    END AS tenure_bucket,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM telco_churn
GROUP BY tenure_bucket
ORDER BY
    CASE tenure_bucket
        WHEN '0-12 Months' THEN 1
        WHEN '13-24 Months' THEN 2
        WHEN '25-48 Months' THEN 3
        ELSE 4
    END;

-- 3. Churn Rate by Payment Method
SELECT
    PaymentMethod,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM telco_churn
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- 4. Average Monthly Charges by Churn
SELECT
    Churn,
    COUNT(*) AS customer_count,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
    ROUND(MIN(MonthlyCharges), 2) AS min_monthly_charges,
    ROUND(MAX(MonthlyCharges), 2) AS max_monthly_charges
FROM telco_churn
GROUP BY Churn;

-- 5. Top Services Among Churned Users
SELECT service_name, churned_users_count,
       ROUND(100.0 * churned_users_count / (SELECT COUNT(*) FROM telco_churn WHERE Churn = 'Yes'), 2) AS pct_of_churned
FROM (
    SELECT 'PhoneService' AS service_name, SUM(CASE WHEN PhoneService = 'Yes' THEN 1 ELSE 0 END) AS churned_users_count
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'MultipleLines', SUM(CASE WHEN MultipleLines = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'Fiber optic Internet', SUM(CASE WHEN InternetService = 'Fiber optic' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'DSL Internet', SUM(CASE WHEN InternetService = 'DSL' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'OnlineSecurity', SUM(CASE WHEN OnlineSecurity = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'OnlineBackup', SUM(CASE WHEN OnlineBackup = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'DeviceProtection', SUM(CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'TechSupport', SUM(CASE WHEN TechSupport = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'StreamingTV', SUM(CASE WHEN StreamingTV = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
    UNION ALL
    SELECT 'StreamingMovies', SUM(CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END)
    FROM telco_churn WHERE Churn = 'Yes'
)
ORDER BY churned_users_count DESC;

-- 6. Revenue Lost to Churn
SELECT
    COUNT(*) AS churned_customers,
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue_lost,
    ROUND(SUM(MonthlyCharges) * 12, 2) AS annualized_revenue_lost,
    ROUND(SUM(CAST(NULLIF(TRIM(TotalCharges), '') AS REAL)), 2) AS historical_total_revenue_from_churned
FROM telco_churn
WHERE Churn = 'Yes';
