"""
Generate 2027 MLB pitcher strikeout rate projections
using historical performance and advanced pitching metrics.

Author: Zack Johnson
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from regression_models import MODEL_CONFIGS, create_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELING_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_dataset.csv"
)

PITCHING_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pitching_seasons_2021_2026.csv"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

TARGET = "target_k_rate"
FORECAST_SEASON = 2027
MIN_BATTERS_FACED = 200

def load_data():
    """
    Load historical modeling observations and identify
    pitchers eligible for 2027 projections.
    """

    train = pd.read_csv(MODELING_PATH)

    pitching = pd.read_csv(PITCHING_PATH)

    forecast = pitching.loc[
        (pitching["season"] == FORECAST_SEASON - 1)
        & (
            pitching["batters_faced"]
            >= MIN_BATTERS_FACED
        )
    ].copy()

    assert len(train) == 1388
    assert len(forecast) == 343

    assert train["target_season"].max() == 2026

    assert not forecast["player_id"].duplicated().any()

    assert (
        train["target_season"] == train["season"] + 1
    ).all()

    print(f"Training observations: {len(train):,}")

    print(
        f"Pitchers eligible for projections: "
        f"{len(forecast):,}"
    )

    return train, forecast

def train_models(train):
    """
    Fit the locked model configurations using all
    available historical outcomes through 2026.
    """

    # M1: Simple regression
    simple_model = LinearRegression()

    simple_model.fit(
        train[["k_rate"]],
        train[TARGET]
    )

    # M4: Pitch characteristics
    advanced_features = MODEL_CONFIGS[
        "M4: Pitch Characteristics"
    ]

    advanced_model = create_model()

    advanced_model.fit(
        train[advanced_features],
        train[TARGET]
    )

    print("\nPRODUCTION SIMPLE REGRESSION MODEL")

    print(
        f"Intercept: {simple_model.intercept_:.6f}"
    )

    print(
        f"Slope: {simple_model.coef_[0]:.6f}"
    )

    return simple_model, advanced_model

def generate_predictions(
    forecast,
    simple_model,
    advanced_model
):
    """
    Generate persistence, simple regression, and
    advanced regression forecasts for 2027.
    """

    advanced_features = MODEL_CONFIGS[
        "M4: Pitch Characteristics"
    ]

    projections = forecast[
        [
            "player_id",
            "player_name",
            "season",
            "age",
            "batters_faced",
            "k_rate",
            "whiff_pct",
            "csw_rate",
            "four_seam_velocity",
            "start_rate"
        ]
    ].copy()

    projections["forecast_season"] = FORECAST_SEASON

    # M0: Persistence
    projections["m0_prediction"] = forecast["k_rate"]

    # M1: Simple regression
    projections["m1_prediction"] = (
        simple_model.predict(
            forecast[["k_rate"]]
        )
    )

    # M4: Pitch characteristics
    projections["m4_prediction"] = (
        advanced_model.predict(
            forecast[advanced_features]
        )
    )

    return projections

def calculate_projection_metrics(projections):
    """
    Calculate expected changes in strikeout rates
    and differences between forecasting models.
    """

    projections["historical_k_pct"] = (
        projections["k_rate"] * 100
    )

    for model in ["m0", "m1", "m4"]:

        projections[f"{model}_projected_k_pct"] = (
            projections[f"{model}_prediction"] * 100
        )

        projections[f"{model}_change_pp"] = (
            projections[f"{model}_prediction"]
            - projections["k_rate"]
        ) * 100

    projections["model_difference_pp"] = (
        projections["m4_prediction"]
        - projections["m1_prediction"]
    ) * 100

    projections["absolute_model_difference_pp"] = (
        projections["model_difference_pp"].abs()
    )

    projections = projections.sort_values(
        "m1_projected_k_pct",
        ascending=False
    ).reset_index(drop=True)

    projections["m1_rank"] = (
        projections["m1_prediction"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    projections["m4_rank"] = (
        projections["m4_prediction"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return projections

def validate_projections(projections):
    """
    Verify that all forecasts are valid and that
    no pitchers are duplicated.
    """

    assert not projections["player_id"].duplicated().any()

    for model in ["m0", "m1", "m4"]:

        values = projections[f"{model}_prediction"]

        assert np.isfinite(values).all()

        assert values.between(0, 1).all()

    assert (
        projections["forecast_season"]
        == FORECAST_SEASON
    ).all()

    assert (
        projections["batters_faced"]
        >= MIN_BATTERS_FACED
    ).all()

    print("\nProjection validation passed.")

def summarize_projections(projections):
    """
    Display projection statistics and the highest
    projected strikeout rates for 2027.
    """

    columns = [
        "historical_k_pct",
        "m1_projected_k_pct",
        "m4_projected_k_pct",
        "m1_change_pp",
        "m4_change_pp",
        "model_difference_pp"
    ]

    print("\nPROJECTION SUMMARY")

    print(
        projections[columns]
        .describe()
        .round(3)
        .to_string()
    )

    display_columns = [
        "player_name",
        "historical_k_pct",
        "m1_projected_k_pct",
        "m4_projected_k_pct",
        "model_difference_pp"
    ]

    print("\nTOP 15 PITCHERS: SIMPLE REGRESSION")

    print(
        projections.nlargest(
            15,
            "m1_projected_k_pct"
        )[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nTOP 15 PITCHERS: ADVANCED MODEL")

    print(
        projections.nlargest(
            15,
            "m4_projected_k_pct"
        )[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nLARGEST POSITIVE MODEL DIFFERENCES")

    print(
        projections.nlargest(
            10,
            "model_difference_pp"
        )[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nLARGEST NEGATIVE MODEL DIFFERENCES")

    print(
        projections.nsmallest(
            10,
            "model_difference_pp"
        )[display_columns]
        .round(2)
        .to_string(index=False)
    )

    output_path = (
        REPORTS_DIR
        / "pitcher_projections_2027.csv"
    )

    projections.to_csv(
        output_path,
        index=False
    )

    print(f"\nProjections saved to: {output_path}")

def main():

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, forecast = load_data()

    simple_model, advanced_model = train_models(
        train
    )

    projections = generate_predictions(
        forecast,
        simple_model,
        advanced_model
    )

    projections = calculate_projection_metrics(
        projections
    )

    validate_projections(projections)

    summarize_projections(projections)

    print(
        "\n2027 MLB pitcher projections "
        "completed successfully."
    )


if __name__ == "__main__":
    main()