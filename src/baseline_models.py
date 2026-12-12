"""
Establish baseline models for predicting future MLB
pitcher strikeout rates.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "modeling_dataset.csv"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_END_YEAR = 2024
VALIDATION_YEAR = 2025

TARGET = "target_k_rate"

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load training and validation observations.
    Reserve 2026 outcomes for final testing.
    """

    df = pd.read_csv(DATA_PATH)

    train = df[
        df["target_season"] <= TRAIN_END_YEAR
    ].copy()

    validation = df[
        df["target_season"] == VALIDATION_YEAR
    ].copy()

    if train.empty or validation.empty:
        raise ValueError("Empty training or validation set")

    print(f"Training observations: {len(train):,}")
    print(f"Validation observations: {len(validation):,}")

    return train, validation

def evaluate_model(
    model_name: str,
    dataset_name: str,
    actual,
    predicted
) -> dict:
    """
    Calculate model performance metrics.
    """

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r_squared = r2_score(actual, predicted)

    return {
        "model": model_name,
        "dataset": dataset_name,
        "mae_pp": mae * 100,
        "rmse_pp": rmse * 100,
        "r_squared": r_squared
    }

def persistence_model(
    train: pd.DataFrame,
    validation: pd.DataFrame
) -> list[dict]:
    """
    Predict future K% using historical K%.
    """

    train_predictions = train["k_rate"]

    validation_predictions = validation["k_rate"]

    return [
        evaluate_model(
            "M0: Persistence",
            "Training",
            train[TARGET],
            train_predictions
        ),
        evaluate_model(
            "M0: Persistence",
            "Validation",
            validation[TARGET],
            validation_predictions
        )
    ]

def simple_regression_model(
    train: pd.DataFrame,
    validation: pd.DataFrame
) -> tuple[LinearRegression, list[dict]]:
    """
    Fit a simple linear regression using historical K%.
    """

    X_train = train[["k_rate"]]
    y_train = train[TARGET]

    X_validation = validation[["k_rate"]]
    y_validation = validation[TARGET]

    model = LinearRegression()

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)

    validation_predictions = model.predict(X_validation)

    print("\nSIMPLE LINEAR REGRESSION")

    print(f"Intercept: {model.intercept_:.6f}")
    print(f"Slope: {model.coef_[0]:.6f}")

    print(
        f"Regression equation: "
        f"Future K% = {model.intercept_:.6f} "
        f"+ {model.coef_[0]:.6f} * Historical K%"
    )

    results = [
        evaluate_model(
            "M1: Simple Regression",
            "Training",
            y_train,
            train_predictions
        ),
        evaluate_model(
            "M1: Simple Regression",
            "Validation",
            y_validation,
            validation_predictions
        )
    ]

    return model, results

def summarize_results(results: list[dict]) -> None:
    """
    Compare baseline model performance.
    """

    results_df = pd.DataFrame(results)

    print("\nBASELINE MODEL PERFORMANCE")

    print(
        results_df.round(4).to_string(index=False)
    )

    validation_results = results_df[
        results_df["dataset"] == "Validation"
    ]

    persistence_mae = validation_results.loc[
        validation_results["model"] == "M0: Persistence",
        "mae_pp"
    ].iloc[0]

    regression_mae = validation_results.loc[
        validation_results["model"] == "M1: Simple Regression",
        "mae_pp"
    ].iloc[0]

    improvement = (
        (persistence_mae - regression_mae)
        / persistence_mae
    ) * 100

    print(
        f"\nValidation MAE improvement: "
        f"{improvement:.2f}%"
    )

    results_df.to_csv(
        REPORTS_DIR / "baseline_model_results.csv",
        index=False
    )

def plot_validation_predictions(
    model: LinearRegression,
    validation: pd.DataFrame
) -> None:
    """
    Compare predicted and actual validation K%.
    """

    actual = validation[TARGET] * 100

    predicted = model.predict(
        validation[["k_rate"]]
    ) * 100

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.scatter(
        actual,
        predicted,
        alpha=0.5,
        s=30
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="gray",
        label="Perfect Prediction"
    )

    ax.set_title(
        "Baseline Regression: Actual vs. Predicted K%"
    )

    ax.set_xlabel("Actual Strikeout Rate (%)")
    ax.set_ylabel("Predicted Strikeout Rate (%)")

    ax.set_xlim(lower - 1, upper + 1)
    ax.set_ylim(lower - 1, upper + 1)

    ax.set_aspect("equal", adjustable="box")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "baseline_validation_predictions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, validation = load_data()

    persistence_results = persistence_model(
        train,
        validation
    )

    model, regression_results = simple_regression_model(
        train,
        validation
    )

    results = persistence_results + regression_results

    summarize_results(results)

    plot_validation_predictions(
        model,
        validation
    )

    print("\nBaseline modeling completed successfully.")


if __name__ == "__main__":
    main()