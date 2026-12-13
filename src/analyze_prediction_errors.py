"""Analyze out-of-sample MLB pitcher strikeout rate prediction errors.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

PREDICTIONS_PATH = REPORTS / "final_test_predictions.csv"
MODELING_PATH = ROOT / "data/processed/modeling_dataset.csv"

MODELS = {
    "M0": "Persistence",
    "M1": "Simple Regression",
    "M4": "Pitch Characteristics"
}

sns.set_theme(style="whitegrid")


def load_data():
    """Load test predictions and merge historical pitcher characteristics."""

    predictions = pd.read_csv(PREDICTIONS_PATH)
    modeling = pd.read_csv(MODELING_PATH)

    characteristics = modeling.loc[
        modeling["target_season"] == 2026,
        ["player_id", "season", "age", "start_rate"]
    ]

    df = predictions.merge(
        characteristics,
        on=["player_id", "season"],
        how="left",
        validate="one_to_one"
    )

    if len(df) != len(predictions):
        raise ValueError("Merge changed the number of observations.")

    if df[["age", "start_rate"]].isna().any().any():
        raise ValueError("Missing pitcher characteristics after merge.")

    if not df["target_season"].eq(2026).all():
        raise ValueError("Unexpected test season.")

    if not df["season"].eq(2025).all():
        raise ValueError("Unexpected historical season.")

    print(f"Test observations: {len(df):,}")
    print("Pitcher characteristics merged successfully.")

    return df

def create_groups(df):
    """Classify pitchers using historical-season characteristics."""

    df = df.copy()

    df["pitching_role"] = np.select(
        [
            df["start_rate"] <= 0.20,
            df["start_rate"] >= 0.80
        ],
        [
            "Reliever",
            "Starter"
        ],
        default="Hybrid"
    )

    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 26, 30, 34, np.inf],
        labels=["25 and under", "26-29", "30-33", "34+"],
        right=False
    )

    df["workload_group"] = pd.cut(
        df["batters_faced"],
        bins=[200, 400, 600, np.inf],
        labels=["200-399 BF", "400-599 BF", "600+ BF"],
        right=False
    )

    df["strikeout_group"] = pd.cut(
        df["k_rate"],
        bins=[0, 0.20, 0.25, 0.30, np.inf],
        labels=["Below 20%", "20-25%", "25-30%", "30%+"],
        right=False
    )

    group_columns = [
        "pitching_role",
        "age_group",
        "workload_group",
        "strikeout_group"
    ]

    if df[group_columns].isna().any().any():
        raise ValueError("Some pitchers were not classified.")

    return df

def calculate_group_metrics(df, group_column):
    """Calculate prediction accuracy within pitcher subgroups."""

    results = []

    for group, subset in df.groupby(group_column, observed=True):

        for model in MODELS:

            residuals = subset[f"{model.lower()}_residual_pp"]
            absolute_errors = residuals.abs()

            results.append({
                "category": group_column,
                "group": group,
                "model": model,
                "observations": len(subset),
                "mae_pp": absolute_errors.mean(),
                "rmse_pp": np.sqrt((residuals ** 2).mean()),
                "mean_residual_pp": residuals.mean(),
                "within_5_pp_pct": (
                    (absolute_errors <= 5).mean() * 100
                )
            })

    return pd.DataFrame(results)

def analyze_individual_errors(df):
    """Compare individual prediction errors across models."""

    df = df.copy()

    df["historical_k_pct"] = df["k_rate"] * 100
    df["actual_k_pct"] = df["target_k_rate"] * 100

    df["m1_predicted_k_pct"] = df["m1_prediction"] * 100
    df["m4_predicted_k_pct"] = df["m4_prediction"] * 100

    df["m4_error_improvement_pp"] = (
        df["m1_absolute_error_pp"]
        - df["m4_absolute_error_pp"]
    )

    df["m4_more_accurate"] = (
        df["m4_absolute_error_pp"]
        < df["m1_absolute_error_pp"]
    )

    df["m1_more_accurate"] = (
        df["m1_absolute_error_pp"]
        < df["m4_absolute_error_pp"]
    )

    return df

def plot_group_errors(results, category, title, filename):
    """Visualize model MAE across pitcher subgroups."""

    subset = results[results["category"] == category]

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        data=subset,
        x="group",
        y="mae_pp",
        hue="model",
        hue_order=["M0", "M1", "M4"],
        errorbar=None
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8)

    plt.title(title)
    plt.xlabel("")
    plt.ylabel("Mean Absolute Error (Percentage Points)")
    plt.legend(title="Model")
    plt.tight_layout()

    plt.savefig(FIGURES / filename, dpi=300)
    plt.close()


def plot_individual_comparison(df):
    """Compare M1 and M4 absolute errors for individual pitchers."""

    plt.figure(figsize=(8, 8))

    x = df["m1_absolute_error_pp"]
    y = df["m4_absolute_error_pp"]

    limit = max(x.max(), y.max()) + 1

    plt.scatter(x, y, alpha=0.55)

    plt.plot(
        [0, limit],
        [0, limit],
        linestyle="--",
        color="gray",
        label="Equal Prediction Error"
    )

    plt.xlim(0, limit)
    plt.ylim(0, limit)

    plt.gca().set_aspect("equal", adjustable="box")

    plt.xlabel("M1 Absolute Error (pp)")
    plt.ylabel("M4 Absolute Error (pp)")
    plt.title("Individual Pitcher Prediction Error Comparison")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "model_error_comparison.png",
        dpi=300
    )

    plt.close()

def main():

    FIGURES.mkdir(parents=True, exist_ok=True)

    df = load_data()
    df = create_groups(df)
    df = analyze_individual_errors(df)

    categories = {
        "pitching_role": (
            "Prediction Error by Pitching Role",
            "error_by_pitching_role.png"
        ),
        "age_group": (
            "Prediction Error by Age Group",
            "error_by_age.png"
        ),
        "workload_group": (
            "Prediction Error by Historical Workload",
            "error_by_workload.png"
        ),
        "strikeout_group": (
            "Prediction Error by Historical Strikeout Rate",
            "error_by_strikeout_rate.png"
        )
    }

    all_results = []

    for category, (title, filename) in categories.items():

        results = calculate_group_metrics(df, category)
        all_results.append(results)

        print(f"\n{title.upper()}")
        print(results.round(4).to_string(index=False))

        plot_group_errors(
            results,
            category,
            title,
            filename
        )

    subgroup_results = pd.concat(
        all_results,
        ignore_index=True
    )

    display_columns = [
        "player_name",
        "historical_k_pct",
        "actual_k_pct",
        "m1_predicted_k_pct",
        "m4_predicted_k_pct",
        "m1_residual_pp",
        "m4_residual_pp",
        "m4_error_improvement_pp"
    ]

    print("\nLARGEST M1 UNDERPREDICTIONS")
    print(
        df.nlargest(10, "m1_residual_pp")[display_columns]
        .round(2).to_string(index=False)
    )

    print("\nLARGEST M1 OVERPREDICTIONS")
    print(
        df.nsmallest(10, "m1_residual_pp")[display_columns]
        .round(2).to_string(index=False)
    )

    print("\nLARGEST M4 IMPROVEMENTS OVER M1")
    print(
        df.nlargest(10, "m4_error_improvement_pp")[display_columns]
        .round(2).to_string(index=False)
    )

    print("\nINDIVIDUAL MODEL COMPARISON")

    m4_wins = df["m4_more_accurate"].sum()
    m1_wins = df["m1_more_accurate"].sum()
    ties = len(df) - m4_wins - m1_wins

    print(f"M4 more accurate: {m4_wins} ({m4_wins / len(df):.2%})")
    print(f"M1 more accurate: {m1_wins} ({m1_wins / len(df):.2%})")
    print(f"Ties: {ties}")

    print(
        f"Average M4 error improvement: "
        f"{df['m4_error_improvement_pp'].mean():.4f} pp"
    )

    subgroup_results.to_csv(
        REPORTS / "subgroup_error_analysis.csv",
        index=False
    )

    df.to_csv(
        REPORTS / "individual_prediction_errors.csv",
        index=False
    )

    plot_individual_comparison(df)

    print("\nError analysis reports saved successfully.")
    print("Prediction error analysis completed successfully.")


if __name__ == "__main__":
    main()