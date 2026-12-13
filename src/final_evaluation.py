"""
Evaluate locked forecasting models on held-out
2026 MLB pitcher strikeout rate data.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression

from baseline_models import evaluate_model

from regression_models import (
    MODEL_CONFIGS,
    create_model
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_dataset.csv"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "target_k_rate"

sns.set_theme(style="whitegrid")

def load_final_data():
    """
    Combine training and validation observations
    while preserving the held-out test season.
    """

    df = pd.read_csv(DATA_PATH)

    train = df.loc[
        df["target_season"].between(2022, 2025)
    ].copy()

    test = df.loc[
        df["target_season"] == 2026
    ].copy()

    assert len(train) == 1116
    assert len(test) == 272

    assert (
        train["target_season"].max()
        < test["target_season"].min()
    )

    assert (
        df["target_season"] == df["season"] + 1
    ).all()

    print("\nFINAL DATASET SPLIT")

    print(f"Training observations: {len(train):,}")
    print(f"Test observations: {len(test):,}")

    print("\nTraining target seasons:")

    print(
        train.groupby("target_season").size()
    )

    print("\nTest target seasons:")

    print(
        test.groupby("target_season").size()
    )

    return train, test

def evaluate_final_models(train, test):
    """
    Refit the predetermined models and evaluate
    their performance on the 2026 test season.
    """

    results = []

    predictions = test[
        [
            "player_id",
            "player_name",
            "season",
            "target_season",
            "batters_faced",
            "target_batters_faced",
            "k_rate",
            TARGET
        ]
    ].copy()

    # M0: Persistence
    predictions["m0_prediction"] = test["k_rate"]

    results.append(
        evaluate_model(
            "M0: Persistence",
            "Test",
            test[TARGET],
            predictions["m0_prediction"]
        )
    )

    # M1: Simple linear regression
    simple_model = LinearRegression()

    simple_model.fit(
        train[["k_rate"]],
        train[TARGET]
    )

    predictions["m1_prediction"] = (
        simple_model.predict(test[["k_rate"]])
    )

    results.append(
        evaluate_model(
            "M1: Simple Regression",
            "Test",
            test[TARGET],
            predictions["m1_prediction"]
        )
    )

    # M4: Pitch characteristics
    features = MODEL_CONFIGS[
        "M4: Pitch Characteristics"
    ]

    advanced_model = create_model()

    advanced_model.fit(
        train[features],
        train[TARGET]
    )

    predictions["m4_prediction"] = (
        advanced_model.predict(test[features])
    )

    results.append(
        evaluate_model(
            "M4: Pitch Characteristics",
            "Test",
            test[TARGET],
            predictions["m4_prediction"]
        )
    )

    print("\nREFITTED PRIMARY MODEL")

    print(
        f"Intercept: {simple_model.intercept_:.6f}"
    )

    print(
        f"Slope: {simple_model.coef_[0]:.6f}"
    )

    print(
        "Regression equation: Future K% = "
        f"{simple_model.intercept_:.6f} + "
        f"{simple_model.coef_[0]:.6f} "
        "* Historical K%"
    )

    results_df = pd.DataFrame(results)

    return results_df, predictions

def summarize_results(results):
    """
    Calculate relative improvements over the
    persistence benchmark.
    """

    baseline_mae = results.loc[
        results["model"] == "M0: Persistence",
        "mae_pp"
    ].iloc[0]

    results["improvement_vs_m0_pct"] = (
        (baseline_mae - results["mae_pp"])
        / baseline_mae
    ) * 100

    print("\nFINAL TEST PERFORMANCE")

    print(
        results.round(4).to_string(index=False)
    )

    results.to_csv(
        REPORTS_DIR / "final_test_results.csv",
        index=False
    )

def save_predictions(predictions):
    """
    Calculate and save pitcher-level test errors.
    """

    for model in ["m0", "m1", "m4"]:

        prediction_col = f"{model}_prediction"

        predictions[f"{model}_residual_pp"] = (
            predictions[TARGET]
            - predictions[prediction_col]
        ) * 100

        predictions[f"{model}_absolute_error_pp"] = (
            predictions[f"{model}_residual_pp"].abs()
        )

        invalid = (
            (predictions[prediction_col] < 0)
            | (predictions[prediction_col] > 1)
        ).sum()

        print(
            f"{model.upper()} out-of-range "
            f"predictions: {invalid}"
        )

    predictions.to_csv(
        REPORTS_DIR / "final_test_predictions.csv",
        index=False
    )

    print("\nPRIMARY MODEL ERROR SUMMARY")

    residuals = predictions["m1_residual_pp"]

    absolute_errors = residuals.abs()

    print(
        f"Mean residual: {residuals.mean():.4f} pp"
    )

    print(
        f"Median absolute error: "
        f"{absolute_errors.median():.4f} pp"
    )

    print(
        f"Predictions within 3 pp: "
        f"{(absolute_errors <= 3).mean() * 100:.2f}%"
    )

    print(
        f"Predictions within 5 pp: "
        f"{(absolute_errors <= 5).mean() * 100:.2f}%"
    )

    print(
        f"Maximum absolute error: "
        f"{absolute_errors.max():.4f} pp"
    )

def plot_test_comparison(results):
    """
    Compare final held-out test performance.
    """

    plot_data = results.sort_values("mae_pp")

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        plot_data["model"],
        plot_data["mae_pp"],
        color="steelblue"
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=5
    )

    ax.invert_yaxis()

    ax.set_xlim(
        0,
        plot_data["mae_pp"].max() * 1.15
    )

    ax.set_title(
        "MLB Strikeout Rate Prediction: "
        "2026 Test Performance"
    )

    ax.set_xlabel(
        "Test MAE (Percentage Points)"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "final_test_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_final_predictions(predictions):
    """
    Visualize primary model predictions against
    actual 2026 strikeout rates.
    """

    actual = predictions[TARGET] * 100

    predicted = predictions["m1_prediction"] * 100

    lower = min(actual.min(), predicted.min()) - 1

    upper = max(actual.max(), predicted.max()) + 1

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        actual,
        predicted,
        alpha=0.5,
        color="steelblue"
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="gray",
        label="Perfect Prediction"
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Actual 2026 Strikeout Rate (%)")

    ax.set_ylabel("Predicted 2026 Strikeout Rate (%)")

    ax.set_title(
        "Final Model: Actual vs. Predicted K%"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "final_actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, test = load_final_data()

    results, predictions = evaluate_final_models(
        train,
        test
    )

    summarize_results(results)

    save_predictions(predictions)

    plot_test_comparison(results)

    plot_final_predictions(predictions)

    print(
        "\nFinal out-of-sample evaluation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()