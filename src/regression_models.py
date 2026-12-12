"""
Develop multiple linear regression models for predicting
future MLB pitcher strikeout rates.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from baseline_models import load_data, evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"

FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "target_k_rate"

TRADITIONAL_FEATURES = [
    "k_rate",
    "bb_rate",
    "age",
    "batters_faced",
    "start_rate"
]

ADVANCED_FEATURES = TRADITIONAL_FEATURES + [
    "whiff_pct",
    "chase_pct",
    "csw_rate"
]

PITCH_FEATURES = ADVANCED_FEATURES + [
    "four_seam_velocity",
    "four_seam_spin",
    "four_seam_ivb",
    "four_seam_usage"
]

MODEL_CONFIGS = {
    "M2: Traditional": TRADITIONAL_FEATURES,
    "M3: Advanced": ADVANCED_FEATURES,
    "M4: Pitch Characteristics": PITCH_FEATURES
}

def create_model() -> Pipeline:
    """
    Create a regression pipeline with missing-value handling.
    """

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "regression",
            LinearRegression()
        )
    ])

    return model

def train_model(
    model_name: str,
    features: list[str],
    train: pd.DataFrame,
    validation: pd.DataFrame
) -> tuple[Pipeline, list[dict]]:
    """
    Train and evaluate a multiple regression model.
    """

    X_train = train[features]
    y_train = train[TARGET]

    X_validation = validation[features]
    y_validation = validation[TARGET]

    model = create_model()

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)

    validation_predictions = model.predict(X_validation)

    results = [
        evaluate_model(
            model_name,
            "Training",
            y_train,
            train_predictions
        ),
        evaluate_model(
            model_name,
            "Validation",
            y_validation,
            validation_predictions
        )
    ]

    print(f"\n{model_name}")
    print(f"Number of original predictors: {len(features)}")

    print(
        f"Training MAE: "
        f"{results[0]['mae_pp']:.4f} pp"
    )

    print(
        f"Validation MAE: "
        f"{results[1]['mae_pp']:.4f} pp"
    )

    invalid_predictions = (
        (validation_predictions < 0)
        | (validation_predictions > 1)
    ).sum()

    print(
        f"Out-of-range validation predictions: "
        f"{invalid_predictions}"
    )

    return model, results

def extract_coefficients(
    model_name: str,
    model: Pipeline
) -> pd.DataFrame:
    """
    Extract fitted regression coefficients.
    """

    imputer = model.named_steps["imputer"]

    regression = model.named_steps["regression"]

    feature_names = imputer.get_feature_names_out()

    coefficients = pd.DataFrame({
        "model": model_name,
        "feature": feature_names,
        "coefficient": regression.coef_
    })

    intercept = pd.DataFrame({
        "model": [model_name],
        "feature": ["intercept"],
        "coefficient": [regression.intercept_]
    })

    return pd.concat(
        [intercept, coefficients],
        ignore_index=True
    )

def compare_models(results: list[dict]) -> pd.DataFrame:
    """
    Compare baseline and multiple regression models.
    """

    baseline_results = pd.read_csv(
        REPORTS_DIR / "baseline_model_results.csv"
    )

    regression_results = pd.DataFrame(results)

    all_results = pd.concat(
        [baseline_results, regression_results],
        ignore_index=True
    )

    validation_results = all_results[
        all_results["dataset"] == "Validation"
    ].copy()

    persistence_mae = validation_results.loc[
        validation_results["model"] == "M0: Persistence",
        "mae_pp"
    ].iloc[0]

    simple_mae = validation_results.loc[
        validation_results["model"] == "M1: Simple Regression",
        "mae_pp"
    ].iloc[0]

    validation_results["improvement_vs_m0_pct"] = (
        (persistence_mae - validation_results["mae_pp"])
        / persistence_mae
    ) * 100

    validation_results["improvement_vs_m1_pct"] = (
        (simple_mae - validation_results["mae_pp"])
        / simple_mae
    ) * 100

    validation_results = validation_results.sort_values(
        "mae_pp"
    )

    print("\nALL MODEL RESULTS")

    print(
        all_results.round(4).to_string(index=False)
    )

    print("\nVALIDATION MODEL RANKINGS")

    print(
        validation_results.round(4).to_string(index=False)
    )

    all_results.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    validation_results.to_csv(
        REPORTS_DIR / "validation_rankings.csv",
        index=False
    )

    return validation_results

def plot_model_comparison(
    results: pd.DataFrame
) -> None:
    """
    Visualize validation MAE across all models.
    """

    plot_data = results.sort_values(
        "mae_pp",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(11, 6))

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

    ax.set_title(
        "MLB Strikeout Rate Prediction: Model Comparison"
    )

    ax.set_xlabel(
        "Validation MAE (Percentage Points)"
    )

    ax.set_xlim(
        0,
        plot_data["mae_pp"].max() * 1.2
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "model_comparison.png",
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

    all_results = []

    all_coefficients = []

    for model_name, features in MODEL_CONFIGS.items():

        model, results = train_model(
            model_name,
            features,
            train,
            validation
        )

        all_results.extend(results)

        coefficients = extract_coefficients(
            model_name,
            model
        )

        all_coefficients.append(coefficients)

    coefficients_df = pd.concat(
        all_coefficients,
        ignore_index=True
    )

    coefficients_df.to_csv(
        REPORTS_DIR / "regression_coefficients.csv",
        index=False
    )

    validation_rankings = compare_models(
        all_results
    )

    plot_model_comparison(
        validation_rankings
    )

    print("\nBEST VALIDATION MODEL")

    print(
        validation_rankings.iloc[0].to_string()
    )

    print(
        "\nMultiple regression modeling "
        "completed successfully."
    )


if __name__ == "__main__":
    main()