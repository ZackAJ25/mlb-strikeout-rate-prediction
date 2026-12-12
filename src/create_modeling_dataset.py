"""
Construct a supervised learning dataset for predicting
future MLB pitcher strikeout rates.

Author: Zack Johnson
"""

import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    PROJECT_ROOT / "database" / "baseball.db"
)

SQL_PATH = (
    PROJECT_ROOT
    / "sql"
    / "create_modeling_dataset.sql"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_dataset.csv"
)

def create_modeling_dataset() -> pd.DataFrame:
    """
    Execute the SQL self-join and return the modeling dataset.
    """

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}"
        )

    query = SQL_PATH.read_text(encoding="utf-8")

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        df = pd.read_sql_query(query, connection)

    finally:
        connection.close()

    return df

def validate_modeling_dataset(df: pd.DataFrame) -> None:
    """
    Verify the integrity of the supervised learning dataset.
    """

    if df.empty:
        raise ValueError("Modeling dataset is empty")

    # Verify unique pitcher-season observations
    duplicates = df.duplicated(
        subset=["player_id", "season"]
    ).sum()

    if duplicates > 0:
        raise ValueError("Duplicate modeling records")

    # Verify consecutive seasons
    if not df["target_season"].eq(df["season"] + 1).all():
        raise ValueError("Nonconsecutive seasons detected")

    # Verify workload requirements
    if not df["batters_faced"].ge(200).all():
        raise ValueError("Invalid historical workload")

    if not df["target_batters_faced"].ge(100).all():
        raise ValueError("Invalid target workload")

    # Verify target variable
    if not df["target_k_rate"].between(0, 1).all():
        raise ValueError("Invalid target strikeout rates")

    # Verify target calculation
    calculated_target = (
        df["target_strikeouts"]
        / df["target_batters_faced"]
    )

    target_difference = (
        calculated_target - df["target_k_rate"]
    ).abs()

    if (target_difference > 1e-10).any():
        raise ValueError("Incorrect target calculation")

    print("\nModeling dataset validation passed.")

def summarize_dataset(df: pd.DataFrame) -> None:
    """
    Display descriptive statistics for the modeling dataset.
    """

    print("\n" + "=" * 50)
    print("MODELING DATASET SUMMARY")
    print("=" * 50)

    print(f"\nTotal observations: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Unique pitchers: {df['player_id'].nunique():,}")

    print("\nObservations by season pair:")

    season_summary = (
        df.groupby(["season", "target_season"])
        .size()
        .reset_index(name="observations")
    )

    print(season_summary.to_string(index=False))

    print("\nHistorical and Future K% Statistics:")

    print(
        df[["k_rate", "target_k_rate"]]
        .describe()
        .round(4)
    )

    print("\nExample Modeling Records:")

    print(
        df[[
            "player_name",
            "season",
            "batters_faced",
            "k_rate",
            "target_season",
            "target_batters_faced",
            "target_k_rate"
        ]].head(10).to_string(index=False)
    )

    print("\nMissing Values:")

    missing = df.isna().sum()

    print(missing[missing > 0])

def main():

    df = create_modeling_dataset()

    validate_modeling_dataset(df)

    summarize_dataset(df)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nModeling dataset saved to: {OUTPUT_PATH}")

    print("\nModeling dataset creation completed successfully.")


if __name__ == "__main__":
    main()