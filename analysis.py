"""
Retail transaction analysis script.

This module loads the provided CSV dataset, prepares the data, performs the
requested analyses, and generates the required visualisations.
"""

from __future__ import annotations

import ast
import calendar
from pathlib import Path
from typing import List

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Project-level paths (resolved once to keep downstream references simple).
DATA_PATH = Path(__file__).resolve().parent / "Retail_Transactions_Dataset.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"


def ensure_output_dirs() -> None:
    """Create output folders if they do not exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def parse_product_list(value: str) -> List[str]:
    """Convert the stringified product list into a real Python list."""
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    cleaned = (
        str(value)
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )
    try:
        parsed = ast.literal_eval(cleaned)
    except (ValueError, SyntaxError):
        return [cleaned.strip()]
    if isinstance(parsed, (list, tuple)):
        return [str(item).strip() for item in parsed]
    return [str(parsed).strip()]


def prepare_data(csv_path: Path) -> pd.DataFrame:
    """Load and clean the retail dataset."""
    # low_memory False avoids dtype fragmentation on large CSVs with mixed strings.
    df = pd.read_csv(csv_path, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])

    numeric_cols = ["Total_Items", "Total_Cost"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalize the TRUE/FALSE flag into actual booleans for easier aggregation.
    df["Discount_Applied"] = (
        df["Discount_Applied"].astype(str).str.upper().map({"TRUE": True, "FALSE": False})
    )

    for col in ["City", "Store_Type", "Customer_Category", "Payment_Method", "Promotion"]:
        fill_value = "None" if col == "Promotion" else "Unknown"
        df[col] = df[col].fillna(fill_value).str.strip()

    df["Promotion"] = df["Promotion"].replace(
        {"": "None", "UNKNOWN": "None", "Unknown": "None"}
    )
    df["Product_List"] = df["Product"].apply(parse_product_list)
    df["Product_Count"] = df["Product_List"].apply(len)

    # Calendar components power the seasonal/monthly aggregations and charts.
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Month_Year"] = df["Date"].dt.to_period("M")

    return df


def print_header(title: str) -> None:
    """Helper to display section headers consistently."""
    line = "=" * len(title)
    print(f"\n{line}\n{title}\n{line}")


def task_basic_exploration(df: pd.DataFrame, product_counts: pd.Series) -> None:
    print_header("Task 2: Basic Exploration")
    print(f"Total transactions: {len(df):,}")
    print(f"Unique customers: {df['Customer_Name'].nunique():,}")
    print("\nTop 5 products sold:")
    print(product_counts.head(5).to_string())
    print("\nCities by transaction volume:")
    print(df["City"].value_counts().to_string())


def task_customer_behaviour(df: pd.DataFrame) -> None:
    print_header("Task 3: Customer Behaviour Analysis")
    avg_spend = df.groupby("Customer_Category")["Total_Cost"].mean().sort_values(ascending=False)
    print("Average spend by customer category (USD):")
    print(avg_spend.round(2).to_string())

    payment_pref = pd.crosstab(
        df["Customer_Category"], df["Payment_Method"], normalize="index"
    ).round(3)
    print("\nPayment method preference within customer categories (row %):")
    print(payment_pref.to_string())

    items_per_store = df.groupby("Store_Type")["Total_Items"].mean().sort_values(ascending=False)
    print("\nAverage number of items per transaction by store type:")
    print(items_per_store.round(2).to_string())


def task_promotion_impact(df: pd.DataFrame) -> None:
    print_header("Task 4: Promotion & Discount Impact")
    discount_cost = df.groupby("Discount_Applied")["Total_Cost"].mean()
    print("Average transaction cost by discount usage:")
    print(discount_cost.round(2).rename(index={True: "Discount Applied", False: "No Discount"}).to_string())

    promo_items = df.groupby("Promotion")["Total_Items"].mean().sort_values(ascending=False)
    print("\nAverage items per promotion type:")
    print(promo_items.round(2).to_string())

    promo_cost = df.groupby("Promotion")["Total_Cost"].mean().sort_values(ascending=False)
    print("\nAverage transaction cost by promotion type:")
    print(promo_cost.round(2).to_string())


def task_seasonality(df: pd.DataFrame, product_counts_by_season: pd.DataFrame) -> None:
    print_header("Task 5: Seasonality Trends")
    season_order = ["Spring", "Summer", "Fall", "Winter"]

    season_revenue = (
        df.groupby("Season")["Total_Cost"].sum().reindex(season_order).dropna().sort_values(ascending=False)
    )
    print("Total revenue by season:")
    print(season_revenue.round(2).to_string())

    season_store = (
        df.groupby(["Season", "Store_Type"])
        .agg(transactions=("Transaction_ID", "count"), avg_spend=("Total_Cost", "mean"))
        .reset_index()
    )
    top_store_pref = season_store.sort_values(["Season", "transactions"], ascending=[True, False]).groupby("Season").head(1)
    print("\nTop store type per season (by transactions) with avg spend:")
    print(top_store_pref.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\nTop product per season (by frequency):")
    print(product_counts_by_season.to_string(index=False))


def create_plots(df: pd.DataFrame) -> None:
    """Generate and save the required charts."""
    sns.set_theme(style="whitegrid")
    season_order = ["Spring", "Summer", "Fall", "Winter"]

    city_counts = df["City"].value_counts().reset_index()
    city_counts.columns = ["City", "Transactions"]
    plt.figure(figsize=(10, 6))
    sns.barplot(data=city_counts, x="Transactions", y="City", hue="City", dodge=False, legend=False, palette="viridis")
    plt.title("Number of Transactions per City")
    plt.xlabel("Transactions")
    plt.ylabel("City")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "transactions_per_city.png")
    plt.close()

    method_counts = df["Payment_Method"].value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(
        method_counts.values,
        labels=method_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=sns.color_palette("pastel"),
    )
    plt.title("Payment Method Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "payment_method_distribution.png")
    plt.close()

    monthly = (
        df.set_index("Date")
        .resample("ME")["Total_Cost"]
        .sum()
        .reset_index()
    )
    monthly["Year"] = monthly["Date"].dt.year
    monthly["Month_Num"] = monthly["Date"].dt.month
    plt.figure(figsize=(12, 6))
    sns.lineplot(
        data=monthly,
        x="Month_Num",
        y="Total_Cost",
        hue="Year",
        marker="o",
        palette="tab10",
    )
    plt.xticks(
        ticks=range(1, 13),
        labels=[calendar.month_abbr[i] for i in range(1, 13)],
    )
    plt.title("Monthly Revenue Trends by Year")
    plt.xlabel("Month")
    plt.ylabel("Revenue (USD)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "monthly_revenue_trends.png")
    plt.close()

    heatmap_data = (
        df.pivot_table(
            values="Total_Cost",
            index="Season",
            columns="Customer_Category",
            aggfunc="sum",
        )
        .reindex(season_order)
    )
    plt.figure(figsize=(12, 6))
    sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="YlGnBu")
    plt.title("Revenue by Season and Customer Category")
    plt.xlabel("Customer Category")
    plt.ylabel("Season")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "season_customer_category_heatmap.png")
    plt.close()

    avg_spend_season = (
        df.groupby("Season")["Total_Cost"].mean().reindex(season_order).dropna()
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=avg_spend_season.reset_index(),
        x="Season",
        y="Total_Cost",
        hue="Season",
        dodge=False,
        palette="rocket",
        legend=False,
    )
    plt.title("Average Spending per Season")
    plt.xlabel("Season")
    plt.ylabel("Average Transaction Value (USD)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "avg_spend_per_season.png")
    plt.close()


def summarize_insights(df: pd.DataFrame) -> None:
    """Print a brief summary of key insights."""
    print_header("Key Insights Summary")

    season_revenue = df.groupby("Season")["Total_Cost"].sum().sort_values(ascending=False)
    top_season = season_revenue.idxmax()
    top_season_value = season_revenue.max()

    category_spend = df.groupby("Customer_Category")["Total_Cost"].mean().sort_values(ascending=False)
    top_category = category_spend.idxmax()
    top_category_value = category_spend.max()

    promo_cost = df.groupby("Promotion")["Total_Cost"].mean().sort_values(ascending=False)
    top_promo = promo_cost.idxmax()
    top_promo_value = promo_cost.max()

    print(
        f"- {top_season} generates the highest seasonal revenue at ${top_season_value:,.0f}."
    )
    print(
        f"- {top_category} customers spend the most per visit on average (${top_category_value:,.2f})."
    )
    print(
        f"- The '{top_promo}' promotion drives the highest average ticket (${top_promo_value:,.2f})."
    )


def run_analysis() -> None:
    ensure_output_dirs()
    df = prepare_data(DATA_PATH)

    # Expand the per-row product list so counts reflect individual items.
    products_exploded = (
        df.explode("Product_List")["Product_List"]
        .dropna()
        .str.strip()
        .replace("", pd.NA)
        .dropna()
    )
    product_counts = products_exploded.value_counts()

    # Capture each season's most frequent product for quick merchandising insight.
    season_product_top = (
        df.explode("Product_List")
        .dropna(subset=["Product_List"])
        .assign(Product_List=lambda d: d["Product_List"].str.strip())
        .groupby(["Season", "Product_List"])
        .size()
        .reset_index(name="count")
        .sort_values(["Season", "count"], ascending=[True, False])
        .groupby("Season")
        .head(1)
    )

    task_basic_exploration(df, product_counts)
    task_customer_behaviour(df)
    task_promotion_impact(df)
    task_seasonality(df, season_product_top)
    create_plots(df)
    summarize_insights(df)

    print("\nFigures saved to:", FIGURES_DIR.resolve())


if __name__ == "__main__":
    run_analysis()
