"""Generate reusable EDA assets for the real estate investment project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import DATA_PATH, clean_data, feature_engineering, load_data  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create EDA tables and charts.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def save_bar_chart(series: pd.Series, path: Path, title: str, xlabel: str, ylabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    series.plot(kind="bar", ax=ax, color="#2f6f73")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_scatter(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = df.sample(min(len(df), 8000), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sample["size_in_sqft"], sample["price_in_lakhs"], s=8, alpha=0.25, color="#4d7c9b")
    ax.set_title("Property Size vs Price")
    ax.set_xlabel("Size in SqFt")
    ax.set_ylabel("Price in Lakhs")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    raw = load_data(args.data)
    cleaned = clean_data(raw)
    engineered = feature_engineering(cleaned)

    city_summary = (
        engineered.groupby("city")
        .agg(
            listings=("id", "count"),
            average_price_lakhs=("price_in_lakhs", "mean"),
            median_price_per_sqft=("price_per_sqft_calc", "median"),
            good_investment_rate=("good_investment", "mean"),
            median_roi_5y_pct=("expected_roi_5y_pct", "median"),
        )
        .sort_values("median_price_per_sqft", ascending=False)
    )
    state_summary = (
        engineered.groupby("state")
        .agg(
            listings=("id", "count"),
            average_price_lakhs=("price_in_lakhs", "mean"),
            median_price_per_sqft=("price_per_sqft_calc", "median"),
            good_investment_rate=("good_investment", "mean"),
        )
        .sort_values("average_price_lakhs", ascending=False)
    )
    property_type_summary = (
        engineered.groupby("property_type")
        .agg(
            listings=("id", "count"),
            average_price_lakhs=("price_in_lakhs", "mean"),
            median_price_per_sqft=("price_per_sqft_calc", "median"),
            median_investment_score=("investment_score", "median"),
        )
        .sort_values("median_investment_score", ascending=False)
    )

    city_summary.to_csv(args.reports_dir / "city_market_summary.csv")
    state_summary.to_csv(args.reports_dir / "state_market_summary.csv")
    property_type_summary.to_csv(args.reports_dir / "property_type_summary.csv")

    summary = {
        "rows": int(len(engineered)),
        "columns": int(len(engineered.columns)),
        "median_price_lakhs": float(engineered["price_in_lakhs"].median()),
        "median_size_sqft": float(engineered["size_in_sqft"].median()),
        "median_price_per_sqft_lakhs": float(engineered["price_per_sqft_calc"].median()),
        "median_expected_roi_5y_pct": float(engineered["expected_roi_5y_pct"].median()),
        "good_investment_rate": float(engineered["good_investment"].mean()),
        "top_good_investment_cities": city_summary.sort_values("good_investment_rate", ascending=False)
        .head(10)
        .reset_index()
        .to_dict(orient="records"),
    }
    (args.reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_bar_chart(
        city_summary["average_price_lakhs"].head(12),
        args.reports_dir / "charts" / "top_city_prices.png",
        "Average Price by City",
        "City",
        "Average Price (Lakhs)",
    )
    save_bar_chart(
        state_summary["good_investment_rate"].head(12) * 100,
        args.reports_dir / "charts" / "state_investment_rate.png",
        "Good Investment Rate by State",
        "State",
        "Good Investment Rate (%)",
    )
    save_scatter(engineered, args.reports_dir / "charts" / "size_price_scatter.png")

    print("EDA assets generated")
    print(f"Reports directory: {args.reports_dir}")


if __name__ == "__main__":
    main()
