"""
Project 2 - Part 1: Bank Customer Churn EDA, Feature Engineering & SQLite Pipeline
Author: Arpit Gupta (github.com/ArpitGupta77)

Loads Kaggle's Bank Customer Churn dataset (data/Churn_Modelling.csv),
performs data quality checks, engineers business features using Pandas & NumPy,
assigns transparent rule-based Risk Tiers (no black-box ML), exports a 3-panel
executive EDA chart, and writes the scored table to a local SQLite database.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "Churn_Modelling.csv"
ASSETS_DIR = PROJECT_ROOT / "assets"
CHART_PATH = ASSETS_DIR / "churn_eda_summary.png"
DB_PATH = PROJECT_ROOT / "bank_churn.db"


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        print(f"[ERROR] Dataset not found at: {csv_path}")
        print("Download 'Churn_Modelling.csv' from:")
        print("https://www.kaggle.com/datasets/saurabhbadole/bank-customer-churn-prediction-dataset")
        print("Place the CSV inside the 'data/' folder and re-run this script.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    raw_rows = len(df)

    # Drop non-analytical columns if present
    drop_cols = [c for c in ["RowNumber", "Surname"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Deduplicate on CustomerId and drop missing critical fields
    df = df.drop_duplicates(subset=["CustomerId"]).dropna().reset_index(drop=True)

    # Standardize string columns
    df["Geography"] = df["Geography"].astype(str).str.strip()
    df["Gender"] = df["Gender"].astype(str).str.strip()

    print(f"Loaded {raw_rows:,} raw rows -> {len(df):,} clean unique customers.")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Age brackets for cohort reporting
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 29, 39, 49, 59, 120],
        labels=["<30", "30-39", "40-49", "50-59", "60+"],
    ).astype(str)

    # 2. Balance-to-Salary ratio (guards against zero salary)
    df["Balance_Salary_Ratio"] = np.where(
        df["EstimatedSalary"] > 0,
        np.round(df["Balance"] / df["EstimatedSalary"], 2),
        0.0,
    )

    # 3. Zero-balance indicator flag
    df["Zero_Balance_Flag"] = np.where(df["Balance"] == 0, 1, 0)

    # 4. Transparent business-rule Risk Tiering (derived from EDA churn drivers)
    #    High Risk:   3+ products (severe churn spike) OR age 45+ & inactive
    #                 OR Germany high-balance (>100k) & inactive
    #    Medium Risk: Inactive member OR age 40+ OR Germany market
    #    Low Risk:    Remaining active, younger/core-product customers
    high_risk = (
        (df["NumOfProducts"] >= 3)
        | ((df["Age"] >= 45) & (df["IsActiveMember"] == 0))
        | ((df["Geography"] == "Germany") & (df["Balance"] > 100000) & (df["IsActiveMember"] == 0))
    )
    medium_risk = (
        (df["IsActiveMember"] == 0)
        | (df["Age"] >= 40)
        | (df["Geography"] == "Germany")
    )

    df["Risk_Tier"] = np.select(
        [high_risk, medium_risk],
        ["High Risk", "Medium Risk"],
        default="Low Risk",
    )

    return df


def print_business_summary(df: pd.DataFrame) -> None:
    overall_churn = df["Exited"].mean() * 100
    active_high_risk = df[(df["Exited"] == 0) & (df["Risk_Tier"] == "High Risk")]
    balance_at_risk = active_high_risk["Balance"].sum()

    print("\n================ EXECUTIVE CHURN SUMMARY ================")
    print(f"Total Customers:                {len(df):,}")
    print(f"Overall Churn Rate:             {overall_churn:.2f}%")
    print(f"Active High-Risk Customers:     {len(active_high_risk):,}")
    print(f"Active High-Risk Balance:       ${balance_at_risk:,.2f}")

    print("\n--- Churn Rate by Geography ---")
    geo = (
        df.groupby("Geography", as_index=False)
        .agg(Customers=("CustomerId", "count"), Churn_Rate_Pct=("Exited", lambda s: round(s.mean() * 100, 2)))
        .sort_values("Churn_Rate_Pct", ascending=False)
    )
    print(geo.to_string(index=False))

    print("\n--- Churn Rate by Number of Products ---")
    prod = (
        df.groupby("NumOfProducts", as_index=False)
        .agg(Customers=("CustomerId", "count"), Churn_Rate_Pct=("Exited", lambda s: round(s.mean() * 100, 2)))
    )
    print(prod.to_string(index=False))

    print("\n--- Rule-Based Risk Tier Validation ---")
    tier_order = ["Low Risk", "Medium Risk", "High Risk"]
    tier = (
        df.groupby("Risk_Tier", as_index=False)
        .agg(
            Customers=("CustomerId", "count"),
            Churn_Rate_Pct=("Exited", lambda s: round(s.mean() * 100, 2)),
            Avg_Balance=("Balance", lambda s: round(s.mean(), 2)),
        )
    )
    tier["Risk_Tier"] = pd.Categorical(tier["Risk_Tier"], categories=tier_order, ordered=True)
    tier = tier.sort_values("Risk_Tier")
    print(tier.to_string(index=False))
    print("=========================================================\n")


def save_eda_chart(df: pd.DataFrame, chart_path: Path) -> None:
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Churn Rate by Geography
    geo_df = (
        df.groupby("Geography", as_index=False)["Exited"]
        .mean()
        .assign(ChurnPct=lambda x: x["Exited"] * 100)
        .sort_values("ChurnPct", ascending=False)
    )
    sns.barplot(
        data=geo_df,
        x="Geography",
        y="ChurnPct",
        hue="Geography",
        palette=["#C0392B", "#2E86C1", "#5DADE2"][: len(geo_df)],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Churn Rate by Geography (%)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Churn Rate (%)")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f%%", padding=3)

    # Panel 2: Churn Rate by Number of Products
    prod_df = (
        df.groupby("NumOfProducts", as_index=False)["Exited"]
        .mean()
        .assign(ChurnPct=lambda x: x["Exited"] * 100)
    )
    prod_df["NumOfProducts"] = prod_df["NumOfProducts"].astype(str)
    sns.barplot(
        data=prod_df,
        x="NumOfProducts",
        y="ChurnPct",
        color="#2E86C1",
        ax=axes[1],
    )
    axes[1].set_title("Churn Rate by Product Count (%)", fontweight="bold")
    axes[1].set_xlabel("Number of Bank Products")
    axes[1].set_ylabel("Churn Rate (%)")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=3)

    # Panel 3: Churn Rate by Business-Rule Risk Tier
    tier_order = ["Low Risk", "Medium Risk", "High Risk"]
    tier_df = (
        df.groupby("Risk_Tier", as_index=False)["Exited"]
        .mean()
        .assign(ChurnPct=lambda x: x["Exited"] * 100)
    )
    tier_df["Risk_Tier"] = pd.Categorical(tier_df["Risk_Tier"], categories=tier_order, ordered=True)
    tier_df = tier_df.sort_values("Risk_Tier")
    sns.barplot(
        data=tier_df,
        x="Risk_Tier",
        y="ChurnPct",
        hue="Risk_Tier",
        palette={"Low Risk": "#27AE60", "Medium Risk": "#F39C12", "High Risk": "#C0392B"},
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Churn Rate by Business-Rule Risk Tier (%)", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Churn Rate (%)")
    for container in axes[2].containers:
        axes[2].bar_label(container, fmt="%.1f%%", padding=3)

    for ax in axes:
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 10))

    fig.suptitle("Bank Customer Churn — Key Drivers & Risk Tier Validation", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved EDA summary chart to: {chart_path}")


def export_to_sqlite(df: pd.DataFrame, db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        df.to_sql("customer_churn_scored", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_geography ON customer_churn_scored (Geography)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_risk_tier ON customer_churn_scored (Risk_Tier)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exited ON customer_churn_scored (Exited)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_age_group ON customer_churn_scored (Age_Group)")
        conn.commit()

    print(f"Exported {len(df):,} rows to SQLite database: {db_path} (table: customer_churn_scored)")


def main() -> None:
    df = load_and_clean(DATA_PATH)
    df = engineer_features(df)
    print_business_summary(df)
    save_eda_chart(df, CHART_PATH)
    export_to_sqlite(df, DB_PATH)


if __name__ == "__main__":
    main()
