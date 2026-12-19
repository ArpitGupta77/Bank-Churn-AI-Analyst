# Bank Customer Churn — Python EDA & Read-Only AI SQL Analyst

An end-to-end retail banking churn analytics project combining **Python (Pandas, NumPy, Matplotlib, Seaborn)**, **SQLite**, and a **Streamlit Read-Only AI SQL Analyst Agent (Gemini 3.5 Flash-Lite)** so non-technical stakeholders can query customer retention metrics in plain English.

> **Live App:** https://bank-churn-ai-analyst-dxxpqmrhgz3h6qqgy8i5tg.streamlit.app/

## Business Problem
Retail banks lose high-balance customers silently before relationship managers can intervene. Instead of building a black-box model that business teams cannot audit, this project:
1. Cleans and profiles 10,000 retail banking customer records (`Churn_Modelling.csv`).
2. Engineers interpretable business features (`Age_Group`, `Balance_Salary_Ratio`, `Zero_Balance_Flag`) and a transparent **rule-based Risk Tier** (`Low Risk`, `Medium Risk`, `High Risk`) using `numpy.select`.
3. Persists the scored dataset into an indexed **SQLite** database (`bank_churn.db`).
4. Exposes a **Read-Only AI SQL Analyst** web app with strict DML/DDL guardrails and automatic SQL error recovery.

## Visual Summary
![Bank Churn EDA Summary](assets/churn_eda_summary.png)

## Live AI SQL Analyst App
![Deployed App Screenshot](assets/streamlit_app.png)

## Architecture & Guardrails
- **Data Pipeline (`01_bank_churn_eda.py`):** Pandas + NumPy cleaning, feature engineering, rule-based risk tiering, Seaborn/Matplotlib 3-panel chart export, and SQLite export to `bank_churn.db` (`customer_churn_scored`).
- **AI SQL Analyst (`app.py`):**
  - Connects to SQLite in strict **read-only mode** (`?mode=ro`).
  - Enforces regex validation permitting only single-statement `SELECT` / `WITH` queries.
  - Runs a **2-attempt auto-retry loop** if SQLite returns a syntax error.
  - Renders interactive tables, automatic bar charts, and 2-bullet executive takeaways grounded strictly in query output.
- **Verification (`sql_verification_queries.sql`):** Six ground-truth SQLite queries used to audit AI-generated SQL accuracy.

## Project Structure
```text
Bank-Churn-AI-Analyst/
├── 01_bank_churn_eda.py          # EDA, feature engineering, chart export & SQLite loader
├── app.py                        # Streamlit Read-Only AI SQL Analyst app
├── sql_verification_queries.sql  # 6 ground-truth SQLite verification queries
├── requirements.txt              # Python dependencies
├── bank_churn.db                 # Generated SQLite database (after running EDA script)
├── assets/
│   └── churn_eda_summary.png     # 3-panel EDA visual
    └── assets/streamlit_app.png  # App Screenshot
└── data/
    └── Churn_Modelling.csv       # Raw Kaggle dataset (download separately)
```

## Quick Start
1. Download `Churn_Modelling.csv` from [Kaggle Bank Customer Churn Dataset](https://www.kaggle.com/datasets/saurabhbadole/bank-customer-churn-prediction-dataset) and place it in `data/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the EDA and SQLite pipeline:
   ```bash
   python 01_bank_churn_eda.py
   ```
4. Launch the AI SQL Analyst locally (requires a free [Gemini API key](https://aistudio.google.com/apikey)):
   ```bash
   streamlit run app.py
   ```
