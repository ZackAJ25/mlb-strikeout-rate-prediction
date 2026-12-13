"""
Identify potential MLB pitcher breakout and regression
candidates using 2027 strikeout rate projections.

Author: Zack Johnson
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

PROJECTIONS_PATH = (
    REPORTS_DIR / "pitcher_projections_2027.csv"
)

BREAKOUT_THRESHOLD = 2.0
REGRESSION_THRESHOLD = -2.0
DISAGREEMENT_THRESHOLD = 1.5

def classify_candidates(df):
    """
    Identify projected improvement, decline, and
    disagreement between forecasting models.
    """

    df = df.copy()

    df["breakout_candidate"] = (
        df["m4_change_pp"] >= BREAKOUT_THRESHOLD
    )

    df["regression_candidate"] = (
        df["m4_change_pp"] <= REGRESSION_THRESHOLD
    )

    df["positive_disagreement"] = (
        df["model_difference_pp"]
        >= DISAGREEMENT_THRESHOLD
    )

    df["negative_disagreement"] = (
        df["model_difference_pp"]
        <= -DISAGREEMENT_THRESHOLD
    )

    df["priority_breakout"] = (
        df["breakout_candidate"]
        & df["positive_disagreement"]
    )

    df["priority_regression"] = (
        df["regression_candidate"]
        & df["negative_disagreement"]
    )

    return df

def summarize_candidates(df):
    """
    Summarize candidate classifications and display
    the most interesting pitchers.
    """

    categories = {
        "Breakout candidates": "breakout_candidate",
        "Regression candidates": "regression_candidate",
        "Positive disagreement": "positive_disagreement",
        "Negative disagreement": "negative_disagreement",
        "Priority breakout": "priority_breakout",
        "Priority regression": "priority_regression"
    }

    print("\nCANDIDATE CLASSIFICATION SUMMARY")

    for label, column in categories.items():

        count = df[column].sum()

        percentage = 100 * count / len(df)

        print(
            f"{label}: {count} "
            f"({percentage:.2f}%)"
        )

    display_columns = [
        "player_name",
        "age",
        "historical_k_pct",
        "m1_projected_k_pct",
        "m4_projected_k_pct",
        "m4_change_pp",
        "model_difference_pp"
    ]

    candidate_groups = {
        "PRIORITY BREAKOUT CANDIDATES": (
            "priority_breakout",
            "m4_change_pp",
            False
        ),
        "PRIORITY REGRESSION CANDIDATES": (
            "priority_regression",
            "m4_change_pp",
            True
        ),
        "TOP PROJECTED IMPROVEMENTS": (
            "breakout_candidate",
            "m4_change_pp",
            False
        ),
        "TOP PROJECTED DECLINES": (
            "regression_candidate",
            "m4_change_pp",
            True
        )
    }

    for title, config in candidate_groups.items():

        flag, sort_column, ascending = config

        candidates = (
            df.loc[df[flag]]
            .sort_values(
                sort_column,
                ascending=ascending
            )
            .head(15)
        )

        print(f"\n{title}")

        print(
            candidates[display_columns]
            .round(2)
            .to_string(index=False)
        )

def plot_candidate_map(df):
    """
    Visualize projected K% changes and disagreement
    between the simple and advanced models.
    """

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 8))

    sns.scatterplot(
        data=df,
        x="model_difference_pp",
        y="m4_change_pp",
        color="gray",
        alpha=0.45,
        label="Eligible pitchers"
    )

    sns.scatterplot(
        data=df.loc[df["priority_breakout"]],
        x="model_difference_pp",
        y="m4_change_pp",
        color="green",
        s=85,
        label="Priority breakout"
    )

    sns.scatterplot(
        data=df.loc[df["priority_regression"]],
        x="model_difference_pp",
        y="m4_change_pp",
        color="red",
        s=85,
        label="Priority regression"
    )

    plt.axhline(0, color="black", alpha=0.5)
    plt.axvline(0, color="black", alpha=0.5)

    plt.axhline(
        BREAKOUT_THRESHOLD,
        color="green",
        linestyle="--",
        alpha=0.6
    )

    plt.axhline(
        REGRESSION_THRESHOLD,
        color="red",
        linestyle="--",
        alpha=0.6
    )

    for threshold in [
        DISAGREEMENT_THRESHOLD,
        -DISAGREEMENT_THRESHOLD
    ]:

        plt.axvline(
            threshold,
            color="gray",
            linestyle="--"
        )

    plt.xlabel("Advanced vs. Simple Model (pp)")
    plt.ylabel("Projected K% Change (pp)")

    plt.title(
        "2027 MLB Pitcher Breakout and "
        "Regression Candidates"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "candidate_map_2027.png",
        dpi=300
    )

    plt.close()

def plot_projected_changes(df):
    """
    Display the ten largest projected improvements
    and declines in strikeout rate.
    """

    improvements = df.nlargest(
        10, "m4_change_pp"
    )

    declines = df.nsmallest(
        10, "m4_change_pp"
    )

    plot_data = pd.concat(
        [improvements, declines]
    ).sort_values("m4_change_pp")

    colors = [
        "green" if value > 0 else "red"
        for value in plot_data["m4_change_pp"]
    ]

    plt.figure(figsize=(11, 9))

    plt.barh(
        plot_data["player_name"],
        plot_data["m4_change_pp"],
        color=colors,
        alpha=0.8
    )

    plt.axvline(0, color="black")

    plt.xlabel(
        "Projected Strikeout Rate Change "
        "(Percentage Points)"
    )

    plt.title(
        "Largest Projected MLB Strikeout Rate "
        "Changes for 2027"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "projected_k_rate_changes.png",
        dpi=300
    )

    plt.close()

def save_candidates(df):

    df.to_csv(
        REPORTS_DIR / "pitcher_candidate_analysis.csv",
        index=False
    )

    df.loc[df["priority_breakout"]].sort_values(
        "m4_change_pp",
        ascending=False
    ).to_csv(
        REPORTS_DIR / "priority_breakout_candidates.csv",
        index=False
    )

    df.loc[df["priority_regression"]].sort_values(
        "m4_change_pp"
    ).to_csv(
        REPORTS_DIR / "priority_regression_candidates.csv",
        index=False
    )

    print("\nCandidate reports saved successfully.")

def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(PROJECTIONS_PATH)

    assert len(df) == 343

    assert not df["player_id"].duplicated().any()

    print(f"Pitchers analyzed: {len(df)}")

    df = classify_candidates(df)

    summarize_candidates(df)

    plot_candidate_map(df)

    plot_projected_changes(df)

    save_candidates(df)

    print(
        "\nCandidate analysis completed successfully."
    )


if __name__ == "__main__":
    main()