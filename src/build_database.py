"""
Build a SQLite database from processed MLB pitching data.

Source: MLB Baseball Savant
Author: Zack Johnson
"""

import sqlite3
from pathlib import Path

import pandas as pd


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pitching_seasons_2021_2026.csv"
)

DATABASE_PATH = (
    PROJECT_ROOT
    / "database"
    / "baseball.db"
)

TABLE_NAME = "pitching_seasons"

def build_database() -> int:
    """
    Import processed pitching data into SQLite.

    Returns:
        Number of records imported.
    """

    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing dataset: {PROCESSED_DATA_PATH}"
        )

    df = pd.read_csv(PROCESSED_DATA_PATH)

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        df.to_sql(
            TABLE_NAME,
            connection,
            if_exists="replace",
            index=False
        )

        connection.execute("""
            CREATE UNIQUE INDEX idx_pitcher_season
            ON pitching_seasons (player_id, season);
        """)

        connection.execute("""
            CREATE INDEX idx_season
            ON pitching_seasons (season);
        """)

        connection.commit()

        print(f"Database created: {DATABASE_PATH}")
        print(f"Table created: {TABLE_NAME}")
        print(f"Records imported: {len(df):,}")

    finally:
        connection.close()

    return len(df)

def verify_database(expected_records: int) -> None:
    """
    Verify the imported database and summarize its contents.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        query = """
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT player_id) AS unique_pitchers,
                MIN(season) AS first_season,
                MAX(season) AS last_season
            FROM pitching_seasons;
        """

        summary = pd.read_sql_query(query, connection)

        print("\nDATABASE SUMMARY")
        print(summary.to_string(index=False))

        query = """
            SELECT
                season,
                COUNT(*) AS pitcher_count,
                SUM(batters_faced) AS total_batters_faced,
                SUM(strikeouts) AS total_strikeouts,
                ROUND(
                    100.0 * SUM(strikeouts)
                    / SUM(batters_faced), 2
                ) AS aggregate_k_pct
            FROM pitching_seasons
            GROUP BY season
            ORDER BY season;
        """

        season_summary = pd.read_sql_query(
            query,
            connection
        )

        print("\nSEASON SUMMARY")
        print(season_summary.to_string(index=False))

        if summary["total_records"].iloc[0] != expected_records:
            raise ValueError("Unexpected database record count")

        print("\nDatabase verification passed.")

    finally:
        connection.close()

def main():

    expected_records = build_database()

    verify_database(expected_records)


if __name__ == "__main__":
    main()