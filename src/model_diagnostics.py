"""
Evaluate regression diagnostics and regularization
for MLB pitcher strikeout rate prediction.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

from baseline_models import load_data, evaluate_model

from regression_models import (
    MODEL_CONFIGS,
    create_model
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "target_k_rate"

RIDGE_ALPHAS = [
    0.01, 0.1, 1, 10, 50, 100, 500
]

sns.set_theme(style="whitegrid")

def calculate_vif(
    train: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate VIF for the original predictors
    in each multiple regression model.
    """

    results = []

    for model_name, features in MODEL_CONFIGS.items():

        imputer = SimpleImputer(strategy="median")

        X = imputer.fit_transform(train[features])

        scaler = StandardScaler()

        X = scaler.fit_transform(X)

        # Include an intercept in auxiliary regressions.
        X = np.column_stack([
            np.ones(len(X)),
            X
        ])

        for i, feature in enumerate(features, start=1):

            vif = variance_inflation_factor(X, i)

            results.append({
                "model": model_name,
                "feature": feature,
                "vif": vif
            })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["model", "vif"],
        ascending=[True, False]
    )

    print("\nVARIANCE INFLATION FACTORS")

    print(
        results_df.round(4).to_string(index=False)
    )

    results_df.to_csv(
        REPORTS_DIR / "variance_inflation_factors.csv",
        index=False
    )

    return results_df

def create_ridge_model(alpha: float) -> Pipeline:
    """
    Create a standardized Ridge regression pipeline.
    """

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "regression",
            Ridge(alpha=alpha)
        )
    ])

def evaluate_ridge_models(
    train: pd.DataFrame,
    validation: pd.DataFrame
) -> pd.DataFrame:
    """
    Compare Ridge configurations using
    chronological validation.
    """

    results = []

    for model_name, features in MODEL_CONFIGS.items():

        X_train = train[features]
        y_train = train[TARGET]

        X_validation = validation[features]
        y_validation = validation[TARGET]

        for alpha in RIDGE_ALPHAS:

            model = create_ridge_model(alpha)

            model.fit(X_train, y_train)

            train_predictions = model.predict(X_train)

            validation_predictions = model.predict(
                X_validation
            )

            train_metrics = evaluate_model(
                model_name,
                "Training",
                y_train,
                train_predictions
            )

            validation_metrics = evaluate_model(
                model_name,
                "Validation",
                y_validation,
                validation_predictions
            )

            results.append({
                "feature_set": model_name,
                "alpha": alpha,
                "train_mae_pp": train_metrics["mae_pp"],
                "validation_mae_pp":
                    validation_metrics["mae_pp"],
                "validation_rmse_pp":
                    validation_metrics["rmse_pp"],
                "validation_r_squared":
                    validation_metrics["r_squared"],
                "invalid_predictions": int(
                    (
                        (validation_predictions < 0)
                        | (validation_predictions > 1)
                    ).sum()
                )
            })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_mae_pp"
    ).reset_index(drop=True)

    print("\nRIDGE REGRESSION RESULTS")

    print(
        results_df.round(4).to_string(index=False)
    )

    results_df.to_csv(
        REPORTS_DIR / "ridge_model_results.csv",
        index=False
    )

    return results_df

def plot_ridge_results(
    results: pd.DataFrame
) -> None:
    """
    Visualize validation error across Ridge penalties.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name, group in results.groupby("feature_set"):

        group = group.sort_values("alpha")

        ax.plot(
            group["alpha"],
            group["validation_mae_pp"],
            marker="o",
            label=model_name
        )

    baseline = pd.read_csv(
        REPORTS_DIR / "baseline_model_results.csv"
    )

    baseline_mae = baseline.loc[
        (baseline["model"] == "M1: Simple Regression")
        & (baseline["dataset"] == "Validation"),
        "mae_pp"
    ].iloc[0]

    ax.axhline(
        baseline_mae,
        color="gray",
        linestyle="--",
        label="M1: Simple Regression"
    )

    ax.set_xscale("log")

    ax.set_title(
        "Ridge Regularization vs. Prediction Error"
    )

    ax.set_xlabel("Regularization Strength (Alpha)")

    ax.set_ylabel(
        "Validation MAE (Percentage Points)"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "ridge_regularization.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def analyze_residuals(
    train: pd.DataFrame,
    validation: pd.DataFrame
) -> None:
    """
    Compare validation residuals for M1 and M4.
    """

    configurations = {
        "M1: Simple Regression": (
            LinearRegression(),
            ["k_rate"]
        ),
        "M4: Pitch Characteristics": (
            create_model(),
            MODEL_CONFIGS["M4: Pitch Characteristics"]
        )
    }

    summaries = []

    for model_name, (model, features) in configurations.items():

        model.fit(
            train[features],
            train[TARGET]
        )

        predicted = model.predict(
            validation[features]
        )

        actual = validation[TARGET].to_numpy()

        residuals = (actual - predicted) * 100

        summaries.append({
            "model": model_name,
            "mean_residual_pp": residuals.mean(),
            "median_residual_pp": np.median(residuals),
            "std_residual_pp": residuals.std(ddof=1),
            "max_absolute_error_pp":
                np.abs(residuals).max(),
            "errors_over_5_pp_pct":
                (np.abs(residuals) > 5).mean() * 100
        })

        fig, axes = plt.subplots(
            1, 2,
            figsize=(13, 5)
        )

        axes[0].scatter(
            predicted * 100,
            residuals,
            alpha=0.5
        )

        axes[0].axhline(
            0,
            color="gray",
            linestyle="--"
        )

        axes[0].set_xlabel("Predicted K%")
        axes[0].set_ylabel("Residual (pp)")
        axes[0].set_title("Residuals vs. Predictions")

        sns.histplot(
            residuals,
            bins=25,
            kde=True,
            ax=axes[1]
        )

        axes[1].axvline(
            0,
            color="gray",
            linestyle="--"
        )

        axes[1].set_xlabel("Residual (pp)")
        axes[1].set_title("Residual Distribution")

        fig.suptitle(model_name)

        fig.tight_layout()

        model_id = model_name.split(":")[0].lower()

        fig.savefig(
            FIGURES_DIR / f"{model_id}_residuals.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    summary_df = pd.DataFrame(summaries)

    print("\nVALIDATION RESIDUAL SUMMARY")

    print(
        summary_df.round(4).to_string(index=False)
    )

    summary_df.to_csv(
        REPORTS_DIR / "residual_summary.csv",
        index=False
    )

def summarize_best_ridge(
    results: pd.DataFrame
) -> None:
    """
    Compare the best Ridge configuration
    against simple linear regression.
    """

    best = results.iloc[0]

    baseline = pd.read_csv(
        REPORTS_DIR / "baseline_model_results.csv"
    )

    baseline_mae = baseline.loc[
        (baseline["model"] == "M1: Simple Regression")
        & (baseline["dataset"] == "Validation"),
        "mae_pp"
    ].iloc[0]

    improvement = (
        (baseline_mae - best["validation_mae_pp"])
        / baseline_mae
    ) * 100

    print("\nBEST RIDGE CONFIGURATION")

    print(best.to_string())

    print(f"\nM1 Validation MAE: {baseline_mae:.4f} pp")

    print(
        f"Best Ridge Validation MAE: "
        f"{best['validation_mae_pp']:.4f} pp"
    )

    print(
        f"MAE improvement over M1: "
        f"{improvement:.4f}%"
    )

def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, validation = load_data()

    calculate_vif(train)

    ridge_results = evaluate_ridge_models(
        train,
        validation
    )

    plot_ridge_results(ridge_results)

    analyze_residuals(train, validation)

    summarize_best_ridge(ridge_results)

    print("\nModel diagnostics completed successfully.")


if __name__ == "__main__":
    main()