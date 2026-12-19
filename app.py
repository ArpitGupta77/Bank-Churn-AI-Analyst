"""
Project 2 - Part 2: Read-Only AI SQL Analyst Agent (Streamlit + Gemini + SQLite)
Author: Arpit Gupta (github.com/ArpitGupta77)

Translates natural-language business questions into safe, read-only SQLite queries,
executes them against bank_churn.db, renders interactive tables & charts, and
generates concise executive takeaways.
"""

import os
import re
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "bank_churn.db"
MODEL_NAME = "gemini-3.5-flash-lite"

SCHEMA_CONTEXT = """
Database: SQLite
Table: customer_churn_scored
Columns:
- CustomerId (INTEGER): Unique customer ID
- CreditScore (INTEGER): Credit score (350-850)
- Geography (TEXT): Country ('France', 'Germany', 'Spain')
- Gender (TEXT): 'Male' or 'Female'
- Age (INTEGER): Customer age in years
- Tenure (INTEGER): Years with the bank (0-10)
- Balance (REAL): Account balance in USD
- NumOfProducts (INTEGER): Number of bank products held (1-4)
- HasCrCard (INTEGER): 1 if customer has a credit card, else 0
- IsActiveMember (INTEGER): 1 if active member, else 0
- EstimatedSalary (REAL): Estimated annual salary in USD
- Exited (INTEGER): 1 if customer churned, 0 if retained
- Age_Group (TEXT): '<30', '30-39', '40-49', '50-59', '60+'
- Balance_Salary_Ratio (REAL): Balance divided by EstimatedSalary
- Zero_Balance_Flag (INTEGER): 1 if Balance == 0, else 0
- Risk_Tier (TEXT): Business-rule segment ('Low Risk', 'Medium Risk', 'High Risk')
"""

EXAMPLE_QUESTIONS = [
    "What is the churn rate and customer count by Geography?",
    "Compare churn rate and average balance across Risk_Tier segments.",
    "Which Age_Group has the highest churn rate?",
    "How much total balance is at risk among retained (Exited = 0) High Risk customers by Geography?",
    "Show churn rate by NumOfProducts and IsActiveMember.",
    "List the top 10 retained High Risk customers with the highest account balance.",
]

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b",
    re.IGNORECASE,
)


def get_api_key() -> str:
    # 1. Streamlit Cloud secrets (if configured)
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    # 2. Local environment variable
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    return ""


def clean_sql(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip().rstrip(";").strip()
    return text


def validate_read_only_sql(sql: str) -> tuple[bool, str]:
    if not sql:
        return False, "Empty SQL query generated."
    if ";" in sql:
        return False, "Blocked: Multiple SQL statements are not allowed."
    if not re.match(r"^(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
        return False, "Blocked: Only read-only SELECT / WITH queries are permitted."
    if FORBIDDEN_SQL_PATTERN.search(sql):
        return False, "Blocked: Query contains a forbidden write/DDL keyword."
    return True, ""


def run_readonly_query(sql: str) -> pd.DataFrame:
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(sql, conn)


def generate_sql(client: genai.Client, question: str, prev_sql: str = "", prev_error: str = "") -> str:
    retry_note = ""
    if prev_sql and prev_error:
        retry_note = (
            f"\nYour previous SQL failed with SQLite error:\n{prev_error}\n"
            f"Previous SQL:\n{prev_sql}\nFix the query and return only valid SQLite SQL."
        )

    prompt = f"""You are a senior SQL data analyst writing SQLite queries.
Use ONLY the table and columns below:
{SCHEMA_CONTEXT}

Rules:
- Return ONLY a single valid SQLite SELECT or WITH query (no markdown, no explanation).
- Compute churn rate as ROUND(AVG(Exited) * 100.0, 2) AS churn_rate_pct.
- Round monetary totals/averages to 2 decimal places.
- Limit detail-row queries to at most 50 rows unless the user specifies otherwise.
{retry_note}

Business Question: {question}
"""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return clean_sql(response.text or "")


def generate_business_summary(client: genai.Client, question: str, df: pd.DataFrame) -> str:
    preview = df.head(15).to_markdown(index=False)
    prompt = f"""You are a retail banking data analyst summarizing a SQL query result for an executive.
Question: {question}

Query Result (top rows):
{preview}

Write exactly 2 concise bullet points stating the key numerical finding and one practical retention action.
Use only numbers present in the table above. Do not invent figures."""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return (response.text or "").strip()


@st.cache_data(ttl=300)
def load_top_kpis() -> dict:
    sql = """
    SELECT
        COUNT(*) AS total_customers,
        ROUND(AVG(Exited) * 100.0, 2) AS churn_rate_pct,
        SUM(CASE WHEN Exited = 0 AND Risk_Tier = 'High Risk' THEN 1 ELSE 0 END) AS active_high_risk,
        ROUND(SUM(CASE WHEN Exited = 0 AND Risk_Tier = 'High Risk' THEN Balance ELSE 0 END), 2) AS balance_at_risk
    FROM customer_churn_scored
    """
    row = run_readonly_query(sql).iloc[0]
    return {
        "total_customers": int(row["total_customers"]),
        "churn_rate_pct": float(row["churn_rate_pct"]),
        "active_high_risk": int(row["active_high_risk"]),
        "balance_at_risk": float(row["balance_at_risk"]),
    }


def main() -> None:
    st.set_page_config(page_title="Bank Churn AI SQL Analyst", page_icon="🏦", layout="wide")
    st.title("🏦 Bank Customer Churn — Read-Only AI SQL Analyst")
    st.caption("Ask business questions in plain English. Powered by SQLite (read-only), Pandas, and Gemini 3.5 Flash-Lite.")

    if not DB_PATH.exists():
        st.error(
            "Database `bank_churn.db` not found. Run `python 01_bank_churn_eda.py` first to generate the SQLite database."
        )
        st.stop()

    # Sidebar: API key & schema info
    with st.sidebar:
        st.header("Configuration")
        default_key = get_api_key()
        api_key = default_key
        if not default_key:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Get a free key at https://aistudio.google.com/apikey",
            ).strip()
        else:
            st.success("Gemini API key loaded from environment/secrets.")

        st.markdown("---")
        st.subheader("Safety Guardrails")
        st.markdown(
            "- **Read-Only SQLite URI** (`?mode=ro`)\n"
            "- **SELECT / WITH only** regex validation\n"
            "- **2-Attempt Auto-Retry** on SQL syntax errors"
        )
        with st.expander("View Table Schema"):
            st.code(SCHEMA_CONTEXT.strip(), language="text")

    # Top KPI strip
    kpis = load_top_kpis()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{kpis['total_customers']:,}")
    c2.metric("Overall Churn Rate", f"{kpis['churn_rate_pct']:.2f}%")
    c3.metric("Active High-Risk Customers", f"{kpis['active_high_risk']:,}")
    c4.metric("Active High-Risk Balance", f"${kpis['balance_at_risk']:,.0f}")

    # Example question buttons
    st.subheader("Try a Business Question")
    btn_cols = st.columns(2)
    if "selected_question" not in st.session_state:
        st.session_state.selected_question = EXAMPLE_QUESTIONS[0]

    for idx, q in enumerate(EXAMPLE_QUESTIONS):
        if btn_cols[idx % 2].button(q, key=f"ex_{idx}", use_container_width=True):
            st.session_state.selected_question = q

    question = st.text_input(
        "Or type your own question:",
        value=st.session_state.selected_question,
        placeholder="e.g., What is the churn rate for inactive customers in Germany?",
    )

    run_clicked = st.button("Run Analysis", type="primary")

    if run_clicked:
        if not api_key:
            st.warning("Enter your free Gemini API key in the sidebar (or set GEMINI_API_KEY) to run queries.")
            st.stop()

        client = genai.Client(api_key=api_key)
        sql = ""
        result_df = None
        last_error = ""

        with st.spinner("Generating and running read-only SQL..."):
            for attempt in range(1, 3):
                sql = generate_sql(client, question, prev_sql=sql, prev_error=last_error)
                is_safe, reason = validate_read_only_sql(sql)
                if not is_safe:
                    st.error(reason)
                    with st.expander("Blocked SQL"):
                        st.code(sql, language="sql")
                    st.stop()
                try:
                    result_df = run_readonly_query(sql)
                    break
                except Exception as exc:
                    last_error = str(exc)
                    if attempt == 2:
                        st.error(f"SQL execution failed after 2 attempts: {last_error}")
                        with st.expander("Last Generated SQL"):
                            st.code(sql, language="sql")
                        st.stop()

        with st.expander("Generated SQL Query", expanded=True):
            st.code(sql, language="sql")

        if result_df is None or result_df.empty:
            st.info("Query returned 0 rows.")
            st.stop()

        # Business takeaway
        with st.spinner("Summarizing findings..."):
            summary = generate_business_summary(client, question, result_df)
        st.markdown("### Executive Takeaway")
        st.markdown(summary)

        # Data table + automatic chart
        col_tbl, col_chart = st.columns([1.2, 1])
        with col_tbl:
            st.markdown("### Query Output")
            st.dataframe(result_df, use_container_width=True)

        with col_chart:
            numeric_cols = result_df.select_dtypes(include="number").columns.tolist()
            non_numeric_cols = [c for c in result_df.columns if c not in numeric_cols]
            if len(result_df) >= 2 and len(result_df) <= 25 and numeric_cols:
                st.markdown("### Quick Visual")
                x_col = non_numeric_cols[0] if non_numeric_cols else result_df.columns[0]
                y_col = numeric_cols[0] if numeric_cols[0] != x_col else (numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0])
                chart_df = result_df[[x_col, y_col]].copy()
                chart_df[x_col] = chart_df[x_col].astype(str)
                st.bar_chart(chart_df.set_index(x_col)[y_col])


if __name__ == "__main__":
    main()
