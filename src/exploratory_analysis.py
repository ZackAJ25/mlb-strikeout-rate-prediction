"""
Perform exploratory data analysis on MLB pitching data.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_dataset.csv"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
)

TRAIN_END_YEAR = 2024

sns.set_theme(style="whitegrid")

def load_training_data() -> pd.DataFrame:
    """
    Load only training observations for exploratory analysis.
    """

    df = pd.read_csv(DATA_PATH)

    training_df = df[
        df["target_season"] <= TRAIN_END_YEAR
    ].copy()

    if training_df.empty:
        raise ValueError("Training dataset is empty")

    print(f"Training observations: {len(training_df):,}")
    print(f"Unique pitchers: {training_df['player_id'].nunique()}")

    print("\nTraining target seasons:")
    print(training_df["target_season"].value_counts().sort_index())

    return training_df

def descriptive_statistics(df: pd.DataFrame) -> None:
    """
    Summarize important pitching metrics.
    """

    columns = [
        "age",
        "batters_faced",
        "k_rate",
        "bb_rate",
        "whiff_pct",
        "chase_pct",
        "swstr_rate",
        "csw_rate",
        "first_strike_pct",
        "start_rate",
        "four_seam_velocity",
        "target_k_rate"
    ]

    print("\nDESCRIPTIVE STATISTICS")

    print(
        df[columns]
        .describe()
        .transpose()
        .round(4)
        .to_string()
    )

def plot_strikeout_distribution(df: pd.DataFrame) -> None:
    """
    Compare historical and future strikeout rate distributions.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        df["k_rate"] * 100,
        bins=25,
        kde=True,
        alpha=0.4,
        label="Historical K%",
        ax=ax
    )

    sns.histplot(
        df["target_k_rate"] * 100,
        bins=25,
        kde=True,
        alpha=0.4,
        label="Future K%",
        ax=ax
    )

    ax.set_title("Historical vs. Future MLB Pitcher Strikeout Rates")
    ax.set_xlabel("Strikeout Rate (%)")
    ax.set_ylabel("Frequency")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "strikeout_rate_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_historical_vs_future(df: pd.DataFrame) -> None:
    """
    Examine the relationship between historical and future K%.
    """

    fig, ax = plt.subplots(figsize=(9, 7))

    x = df["k_rate"] * 100
    y = df["target_k_rate"] * 100

    sns.regplot(
        x=x,
        y=y,
        scatter_kws={"alpha": 0.4, "s": 25},
        line_kws={"linewidth": 2},
        ci=None,
        ax=ax
    )

    lower = min(x.min(), y.min())
    upper = max(x.max(), y.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="gray",
        label="No Change"
    )

    ax.set_title("Historical K% vs. Next-Season K%")
    ax.set_xlabel("Historical Strikeout Rate (%)")
    ax.set_ylabel("Next-Season Strikeout Rate (%)")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "historical_vs_future_k_rate.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def analyze_strikeout_changes(df: pd.DataFrame) -> None:
    """
    Examine changes in strikeout rates between seasons.
    """

    changes = df["target_k_rate"] - df["k_rate"]

    print("\nYEAR-TO-YEAR STRIKEOUT RATE CHANGES")

    print(f"Mean change: {changes.mean() * 100:.2f} pp")
    print(f"Median change: {changes.median() * 100:.2f} pp")
    print(f"Standard deviation: {changes.std() * 100:.2f} pp")

    print(f"Pitchers improving: {(changes > 0).mean():.2%}")
    print(f"Pitchers declining: {(changes < 0).mean():.2%}")

    print(
        f"Improvement of 5+ pp: "
        f"{(changes >= 0.05).sum()}"
    )

    print(
        f"Decline of 5+ pp: "
        f"{(changes <= -0.05).sum()}"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        changes * 100,
        bins=30,
        kde=True,
        ax=ax
    )

    ax.axvline(
        0,
        color="gray",
        linestyle="--",
        label="No Change"
    )

    ax.axvline(
        changes.mean() * 100,
        color="red",
        linestyle="--",
        label="Mean Change"
    )

    ax.set_title("Year-to-Year Changes in MLB Pitcher Strikeout Rates")
    ax.set_xlabel("Change in K% (Percentage Points)")
    ax.set_ylabel("Frequency")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "strikeout_rate_changes.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_training_data()

    descriptive_statistics(df)

    plot_strikeout_distribution(df)

    plot_historical_vs_future(df)

    analyze_strikeout_changes(df)

    print(f"\nFigures saved to: {FIGURES_DIR}")

    print("\nExploratory data analysis completed successfully.")


if __name__ == "__main__":
    main()