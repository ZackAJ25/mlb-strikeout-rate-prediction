"""
Validate, combine, and prepare historical MLB pitching data.

Source: MLB Baseball Savant
Seasons: 2021-2026
Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

START_YEAR = 2021
END_YEAR = 2026

MIN_FEATURE_BF = 200
MIN_TARGET_BF = 100

def load_historical_data() -> pd.DataFrame:
    """
    Load and combine annual Baseball Savant pitching datasets.

    Returns:
        A DataFrame containing all historical pitcher seasons.
    """

    datasets = []
    expected_columns = None

    for year in range(START_YEAR, END_YEAR + 1):

        file_path = RAW_DATA_DIR / f"savant_pitching_{year}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing dataset: {file_path}"
            )

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(f"Empty dataset for {year}")

        # Verify that the file contains the correct season
        if not df["year"].eq(year).all():
            raise ValueError(
                f"Incorrect season detected in {file_path.name}"
            )

        # Verify consistent columns across seasons
        if expected_columns is None:
            expected_columns = set(df.columns)

        elif set(df.columns) != expected_columns:
            raise ValueError(
                f"Inconsistent columns detected in {year}"
            )

        print(
            f"Loaded {year}: "
            f"{len(df):,} rows, {len(df.columns)} columns"
        )

        datasets.append(df)

    combined_df = pd.concat(
        datasets,
        ignore_index=True
    )

    return combined_df

def validate_data(df: pd.DataFrame) -> None:
    """
    Perform initial data integrity and quality checks.
    """

    print("\n" + "=" * 50)
    print("DATA VALIDATION REPORT")
    print("=" * 50)

    print(f"\nTotal observations: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Unique pitchers: {df['player_id'].nunique():,}")

    # Observations by season
    print("\nPitcher-season observations:")
    print(df.groupby("year").size())

    # Check missing identifiers
    if df[["player_id", "year"]].isna().any().any():
        raise ValueError("Missing player or season identifiers")

    # Check duplicate pitcher-season records
    duplicates = df.duplicated(
        subset=["player_id", "year"]
    ).sum()

    print(f"\nDuplicate pitcher-season records: {duplicates}")

    if duplicates > 0:
        raise ValueError("Duplicate pitcher-season records detected")

    # Validate strikeouts and batters faced
    invalid_records = df[
        df["pa"].isna()
        | df["strikeout"].isna()
        | (df["pa"] <= 0)
        | (df["strikeout"] < 0)
        | (df["strikeout"] > df["pa"])
    ]

    print(f"Invalid pitching records: {len(invalid_records)}")

    if not invalid_records.empty:
        raise ValueError("Invalid pitching records detected")

    # Missing values
    missing = df.isna().sum()
    missing = missing[missing > 0]

    print("\nColumns containing missing values:")
    print(missing)

    # Workload eligibility by season
    print("\nPitchers with at least 200 BF by season:")
    print(
        df[df["pa"] >= MIN_FEATURE_BF]
        .groupby("year")
        .size()
    )

    print("\nData validation completed successfully.")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names and prepare pitching statistics
    for feature engineering.
    """

    df = df.copy()

    column_mapping = {
        "last_name, first_name": "player_name",
        "player_id": "player_id",
        "year": "season",
        "player_age": "age",
        "p_game": "games",
        "p_formatted_ip": "innings_pitched",
        "pa": "batters_faced",
        "strikeout": "strikeouts",
        "walk": "walks",
        "k_percent": "k_pct",
        "bb_percent": "bb_pct",
        "p_called_strike": "called_strikes",
        "p_starting_p": "games_started",
        "p_swinging_strike": "swinging_strikes",
        "woba": "woba",
        "xwoba": "xwoba",
        "z_swing_percent": "zone_swing_pct",
        "z_swing_miss_percent": "zone_whiff_pct",
        "oz_swing_percent": "chase_pct",
        "oz_swing_miss_percent": "chase_whiff_pct",
        "meatball_percent": "meatball_pct",
        "pitch_count": "total_pitches",
        "edge_percent": "edge_pct",
        "whiff_percent": "whiff_pct",
        "swing_percent": "swing_pct",
        "f_strike_percent": "first_strike_pct",
        "pitch_hand": "pitch_hand",
        "n_ff_formatted": "four_seam_usage",
        "ff_avg_speed": "four_seam_velocity",
        "ff_avg_spin": "four_seam_spin",
        "ff_avg_break_x": "four_seam_horizontal_break",
        "ff_avg_break_z_induced": "four_seam_ivb"
    }

    df = df.rename(columns=column_mapping)

        # Standardize percentage-based statistics
    percentage_columns = [
        "k_pct",
        "bb_pct",
        "zone_swing_pct",
        "zone_whiff_pct",
        "chase_pct",
        "chase_whiff_pct",
        "meatball_pct",
        "edge_pct",
        "whiff_pct",
        "swing_pct",
        "first_strike_pct"
    ]

    for column in percentage_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if not df[column].dropna().between(0, 100).all():
            raise ValueError(
                f"Invalid percentage values in {column}"
            )

        df[column] = df[column] / 100

        # Convert four-seam usage to a decimal
    df["four_seam_usage"] = pd.to_numeric(
        df["four_seam_usage"],
        errors="raise"
    )

    if not df["four_seam_usage"].dropna().between(0, 100).all():
        raise ValueError("Invalid four-seam usage values")

    df["four_seam_usage"] = df["four_seam_usage"] / 100

        # Convert baseball innings notation to outs recorded
    whole_innings = np.floor(df["innings_pitched"]).astype(int)

    partial_innings = np.rint(
        (df["innings_pitched"] - whole_innings) * 10
    ).astype(int)

    if not partial_innings.isin([0, 1, 2]).all():
        raise ValueError("Invalid innings pitched notation")

    df["outs_recorded"] = (
        whole_innings * 3 + partial_innings
    )

    # Convert outs into numerical innings
    df["innings_pitched"] = df["outs_recorded"] / 3

    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional pitching performance metrics.
    """

    df = df.copy()

    # Calculate unrounded strikeout and walk rates
    df["k_rate"] = (
        df["strikeouts"] / df["batters_faced"]
    )

    df["bb_rate"] = (
        df["walks"] / df["batters_faced"]
    )

    # Calculate strikeout minus walk rate
    df["k_bb_rate"] = (
        df["k_rate"] - df["bb_rate"]
    )

    # Calculate average pitches per batter faced
    df["pitches_per_batter"] = (
        df["total_pitches"] / df["batters_faced"]
    )

        # Calculate called strike rate
    df["called_strike_rate"] = (
        df["called_strikes"] / df["total_pitches"]
    )

    # Calculate swinging strike rate
    df["swstr_rate"] = (
        df["swinging_strikes"] / df["total_pitches"]
    )

    # Calculate called strikes plus whiffs rate
    df["csw_rate"] = (
        (df["called_strikes"] + df["swinging_strikes"])
        / df["total_pitches"]
    )

    # Calculate proportion of appearances as a starter
    df["start_rate"] = (
        df["games_started"] / df["games"]
    )

    return df

def validate_features(df: pd.DataFrame) -> None:
    """
    Verify the accuracy and valid ranges of engineered features.
    """

    rate_columns = [
        "k_rate",
        "bb_rate",
        "called_strike_rate",
        "swstr_rate",
        "csw_rate",
        "start_rate"
    ]

    for column in rate_columns:

        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Invalid values detected in {column}"
            )

    # Verify calculated K% against reported K%
    k_difference = (
        df["k_rate"] - df["k_pct"]
    ).abs()

    if (k_difference > 0.00051).any():
        raise ValueError("Calculated K% does not match source K%")

    # Verify calculated BB% against reported BB%
    bb_difference = (
        df["bb_rate"] - df["bb_pct"]
    ).abs()

    if (bb_difference > 0.00051).any():
        raise ValueError("Calculated BB% does not match source BB%")

    print("\nEngineered feature validation passed.")

    print(f"Maximum K% difference: {k_difference.max():.6f}")
    print(f"Maximum BB% difference: {bb_difference.max():.6f}")

def save_processed_data(df: pd.DataFrame) -> None:
    """
    Save the cleaned historical pitching dataset.
    """

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DATA_DIR
        / "pitching_seasons_2021_2026.csv"
    )

    df.to_csv(output_path, index=False)

    print(f"\nProcessed dataset saved to: {output_path}")
    print(f"Total observations: {len(df):,}")
    print(f"Total features and columns: {len(df.columns)}")

def main():

    df = load_historical_data()

    validate_data(df)

    df = clean_data(df)

    df = engineer_features(df)

    validate_features(df)

    print("\n" + "=" * 50)
    print("FEATURE ENGINEERING REPORT")
    print("=" * 50)

    print(
        df[[
            "k_rate",
            "bb_rate",
            "k_bb_rate",
            "called_strike_rate",
            "swstr_rate",
            "csw_rate",
            "start_rate",
            "pitches_per_batter"
        ]].describe().round(4)
    )

    save_processed_data(df)

    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()