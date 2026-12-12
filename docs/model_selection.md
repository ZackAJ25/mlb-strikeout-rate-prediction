# Model Selection and Validation

## Evaluation Methodology

Models were trained using target seasons 2022–2024 and evaluated using the 2025 validation season. The 2026 target season was reserved for final testing.

Mean absolute error (MAE), expressed in percentage points, was selected as the primary evaluation metric. RMSE and R² were used as secondary metrics.

## Validation Results

| Model | MAE (pp) | RMSE (pp) | R² |
|---|---:|---:|---:|
| M0: Persistence | 3.3135 | 4.2043 | 0.3946 |
| M1: Simple Regression | 2.9851 | 3.8356 | 0.4962 |
| M2: Traditional | 3.0167 | 3.8601 | 0.4897 |
| M3: Advanced | 2.9980 | 3.8302 | 0.4976 |
| M4: Pitch Characteristics | 3.0010 | 3.8027 | 0.5048 |

## Multicollinearity

Variance inflation factor analysis identified elevated multicollinearity among historical strikeout rate and Whiff%. The highest observed VIF was 6.4674.

## Regularization

Twenty-one Ridge regression configurations were evaluated across three feature sets and seven regularization strengths.

The best Ridge configuration used the advanced feature set with alpha = 0.01 and achieved a validation MAE of 2.9980 percentage points.

No Ridge configuration outperformed simple linear regression in validation MAE.

## Selected Model

M1: Simple Linear Regression was selected as the primary forecasting model based on its lowest validation MAE, interpretability, and minimal data requirements.

Regression equation:

Future K% = 0.061119 + 0.705523 × Historical K%

The model reduced validation MAE by 9.91% relative to the persistence baseline.

M4 was retained as an advanced comparison model because of its lower validation RMSE and higher R².

## Limitations

- Validation was conducted using a single target season.
- Small performance differences do not establish statistical superiority.
- Repeated validation comparisons may introduce model selection bias.
- The modeling population is conditional on pitchers meeting historical and future workload requirements.
- Stuff+ was not included because the required FanGraphs data export was unavailable without membership.
- Physical pitch characteristics were limited to four-seam fastball metrics.

## Next Steps

Evaluate the locked primary model and predetermined comparison models on the held-out 2026 test dataset before generating 2027 projections.