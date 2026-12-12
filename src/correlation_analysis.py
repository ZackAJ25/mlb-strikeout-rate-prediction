"""
Analyze relationships between historical pitching metrics
and future MLB pitcher strikeout rates.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "modeling_dataset.csv"
)

FIGURES_DIR = (
    PROJECT_ROOT / "reports" / "figures"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_END_YEAR = 2024

TARGET = "target_k_rate"

sns.set_theme(style="whitegrid")

CANDIDATE_FEATURES = [
    "age",
    "batters_faced",
    "start_rate",
    "k_rate",
    "bb_rate",
    "k_bb_rate",
    "whiff_pct",
    "chase_pct",
    "chase_whiff_pct",
    "zone_whiff_pct",
    "zone_swing_pct",
    "swing_pct",
    "swstr_rate",
    "called_strike_rate",
    "csw_rate",
    "first_strike_pct",
    "edge_pct",
    "meatball_pct",
    "pitches_per_batter",
    "xwoba",
    "four_seam_usage",
    "four_seam_velocity",
    "four_seam_spin",
    "four_seam_horizontal_break",
    "four_seam_ivb"
]

def load_training_data() -> pd.DataFrame:
    """
    Load only training observations.
    """

    df = pd.read_csv(DATA_PATH)

    df = df[
        df["target_season"] <= TRAIN_END_YEAR
    ].copy()

    if df.empty:
        raise ValueError("Training dataset is empty")

    return df

def calculate_target_correlations(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate Pearson correlations between candidate
    predictors and future strikeout rates.
    """

    results = []

    for feature in CANDIDATE_FEATURES:

        valid_data = df[[feature, TARGET]].dropna()

        correlation = valid_data[feature].corr(
            valid_data[TARGET]
        )

        results.append({
            "feature": feature,
            "correlation": correlation,
            "absolute_correlation": abs(correlation),
            "observations": len(valid_data)
        })

    correlations = pd.DataFrame(results)

    correlations = correlations.sort_values(
        "absolute_correlation",
        ascending=False
    ).reset_index(drop=True)

    print("\nCORRELATIONS WITH FUTURE K%")

    print(
        correlations.round(4).to_string(index=False)
    )

    correlations.to_csv(
        REPORTS_DIR / "target_correlations.csv",
        index=False
    )

    return correlations

def plot_target_correlations(
    correlations: pd.DataFrame
) -> None:
    """
    Visualize correlations with future strikeout rates.
    """

    plot_data = correlations.sort_values(
        "correlation"
    )

    colors = [
        "steelblue" if value >= 0 else "indianred"
        for value in plot_data["correlation"]
    ]

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.barh(
        plot_data["feature"],
        plot_data["correlation"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlim(-1, 1)

    ax.set_title(
        "Historical Pitching Metrics vs. Next-Season K%"
    )

    ax.set_xlabel("Pearson Correlation Coefficient")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "target_correlations.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_correlation_matrix(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Visualize correlations among candidate predictors.
    """

    correlation_matrix = df[
        CANDIDATE_FEATURES + [TARGET]
    ].corr()

    mask = np.triu(
        np.ones_like(
            correlation_matrix,
            dtype=bool
        ),
        k=1
    )

    fig, ax = plt.subplots(figsize=(16, 13))

    sns.heatmap(
        correlation_matrix,
        mask=mask,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.3,
        ax=ax
    )

    ax.set_title(
        "MLB Pitching Metrics Correlation Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "correlation_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return correlation_matrix

def identify_correlated_features(
    correlation_matrix: pd.DataFrame,
    threshold: float = 0.80
) -> None:
    """
    Identify strongly correlated predictor pairs.
    """

    matrix = correlation_matrix.loc[
        CANDIDATE_FEATURES,
        CANDIDATE_FEATURES
    ]

    pairs = []

    for i in range(len(CANDIDATE_FEATURES)):

        for j in range(i + 1, len(CANDIDATE_FEATURES)):

            feature_1 = CANDIDATE_FEATURES[i]
            feature_2 = CANDIDATE_FEATURES[j]

            correlation = matrix.loc[
                feature_1,
                feature_2
            ]

            if abs(correlation) >= threshold:

                pairs.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation": correlation,
                    "absolute_correlation": abs(correlation)
                })

    print("\nHIGHLY CORRELATED PREDICTORS")

    if not pairs:
        print("No highly correlated pairs found.")
        return

    results = pd.DataFrame(pairs)

    results = results.sort_values(
        "absolute_correlation",
        ascending=False
    )

    print(results.round(4).to_string(index=False))

def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_training_data()

    print(f"Training observations: {len(df):,}")

    correlations = calculate_target_correlations(df)

    plot_target_correlations(correlations)

    correlation_matrix = plot_correlation_matrix(df)

    identify_correlated_features(correlation_matrix)

    print(f"\nFigures saved to: {FIGURES_DIR}")

    print("\nCorrelation analysis completed successfully.")


if __name__ == "__main__":
    main()