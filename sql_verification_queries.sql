-- Ground-Truth SQLite Verification Queries for Bank Churn AI Analyst
-- Run these in DB Browser for SQLite or Python sqlite3 to cross-check AI agent outputs.

-- Q1: Churn rate and customer count by Geography
SELECT
    Geography,
    COUNT(*) AS customers,
    SUM(Exited) AS churned,
    ROUND(AVG(Exited) * 100.0, 2) AS churn_rate_pct
FROM customer_churn_scored
GROUP BY Geography
ORDER BY churn_rate_pct DESC;

-- Q2: Churn rate and average balance across business-rule Risk_Tier segments
SELECT
    Risk_Tier,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100.0, 2) AS churn_rate_pct,
    ROUND(AVG(Balance), 2) AS avg_balance
FROM customer_churn_scored
GROUP BY Risk_Tier
ORDER BY churn_rate_pct DESC;

-- Q3: Churn rate by Age_Group
SELECT
    Age_Group,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100.0, 2) AS churn_rate_pct
FROM customer_churn_scored
GROUP BY Age_Group
ORDER BY churn_rate_pct DESC;

-- Q4: Retained (Exited = 0) High Risk customers and total balance at risk by Geography
SELECT
    Geography,
    COUNT(*) AS active_high_risk_customers,
    ROUND(SUM(Balance), 2) AS total_balance_at_risk
FROM customer_churn_scored
WHERE Exited = 0 AND Risk_Tier = 'High Risk'
GROUP BY Geography
ORDER BY total_balance_at_risk DESC;

-- Q5: Churn rate by NumOfProducts and IsActiveMember
SELECT
    NumOfProducts,
    IsActiveMember,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100.0, 2) AS churn_rate_pct
FROM customer_churn_scored
GROUP BY NumOfProducts, IsActiveMember
ORDER BY NumOfProducts, IsActiveMember;

-- Q6: Top 10 retained High Risk customers by Account Balance
SELECT
    CustomerId,
    Geography,
    Age,
    NumOfProducts,
    IsActiveMember,
    ROUND(Balance, 2) AS balance,
    Risk_Tier
FROM customer_churn_scored
WHERE Exited = 0 AND Risk_Tier = 'High Risk'
ORDER BY Balance DESC
LIMIT 10;
