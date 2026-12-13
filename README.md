
# Predicting MLB Pitcher Strikeout Rates Using Advanced Pitching Metrics

## Project Overview

This research project investigates whether advanced pitching metrics improve future Major League Baseball pitcher strikeout rate (K%) predictions beyond historical performance and traditional pitching statistics.

Using MLB Statcast data from the 2021–2026 seasons, this project develops an end-to-end statistical modeling pipeline incorporating data cleaning, SQL database management, feature engineering, exploratory data analysis, regression modeling, chronological validation, and prospective player projections.

The objective is to generate actionable insights relevant to baseball research and development, player evaluation, scouting, and pitcher development.

## Key Findings

- Constructed a supervised learning dataset containing **1,388 pitcher-season observations**.
- Achieved a **15.29% reduction in held-out test MAE** relative to a historical strikeout rate persistence baseline using the advanced model.
- Achieved an out-of-sample **R² of 0.5141** using advanced pitching metrics.
- Generated **2027 strikeout rate projections for 343 MLB pitchers**.
- Identified **7 priority breakout candidates** and **12 priority regression candidates**.
- Found that advanced pitching metrics improved MAE across all 14 evaluated pitcher subgroups in the 2026 test dataset.
- Demonstrated the importance of regression toward the mean when forecasting pitchers with exceptionally high historical strikeout rates.

## Research Report

[Read the Full Research Report (PDF)](reports/MLB_Strikeout_Rate_Research_Report.pdf)

The report provides a detailed explanation of the research methodology, statistical modeling, out-of-sample evaluation, pitcher case studies, prospective projections, limitations, and baseball operations applications.

## Research Questions

1. How accurately can future MLB pitcher strikeout rates be predicted using historical pitching performance?
2. Do advanced pitching metrics provide incremental predictive value beyond historical strikeout rate?
3. Which pitching characteristics exhibit the strongest relationships with future strikeout performance?
4. How does prediction accuracy vary across pitching roles, age groups, workloads, and historical strikeout rates?
5. Can statistical models identify potential breakout and regression candidates for further scouting and player evaluation?

## Data Sources

Historical pitching data was obtained from [MLB Baseball Savant](https://baseballsavant.mlb.com/), utilizing Statcast pitching metrics.

The analysis covers the 2021–2026 MLB seasons.

Observations are organized at the pitcher-season level and linked across consecutive seasons using unique player identifiers.

[Detailed Data Sources and Acquisition Instructions](docs/data_sources.md)

### Eligibility Requirements

To qualify for the supervised learning dataset, pitchers must have:

- At least 200 batters faced during the historical season.
- At least 100 batters faced during the subsequent target season.
- Observations from consecutive MLB seasons.
- Valid historical and future strikeout rate calculations.

The resulting dataset contains 1,388 pitcher-season pairs.

### Target Variable

The target variable is the pitcher's strikeout rate in the subsequent MLB season.

**K% = Strikeouts / Batters Faced**

Historical-season statistics are used to predict future-season strikeout rates.

Strikeout rates are represented as proportions during modeling and converted to percentages or percentage points when reporting results.

## Technical Skills and Technologies

| Category | Technologies and Methods |
| --- | --- |
| Programming | Python, SQL |
| Database Management | SQLite, relational databases, SQL self-joins |
| Data Processing | pandas, NumPy, data cleaning, feature engineering |
| Statistical Modeling | Linear regression, multiple regression, Ridge regression |
| Model Evaluation | MAE, RMSE, R², chronological validation |
| Statistical Diagnostics | Residual analysis, correlation analysis, variance inflation factors |
| Data Visualization | Matplotlib, seaborn |
| Version Control | Git, GitHub |
| Research | Baseball analytics, player evaluation, statistical interpretation |

## Research Methodology

### 1. Data Preparation

- Import and standardize historical Statcast datasets.
- Clean missing, inconsistent, and duplicate observations.
- Construct historical pitching performance metrics.
- Validate player identifiers and pitcher-season records.

### 2. Database Management

- Construct a relational SQLite database.
- Store standardized historical pitching statistics.
- Execute SQL queries to filter and retrieve observations.
- Perform a SQL self-join to connect historical pitcher performance with subsequent-season outcomes.
- Validate workload requirements and target calculations.

### 3. Feature Engineering

Predictor variables include:

**Traditional pitching characteristics**

- Historical strikeout rate
- Walk rate
- Age
- Batters faced
- Start rate

**Advanced pitching metrics**

- Whiff percentage
- Called strike plus whiff rate (CSW%)
- Chase percentage

**Four-seam fastball characteristics**

- Average velocity
- Usage percentage
- Induced vertical break
- Spin rate

Additional pitching metrics were examined during exploratory analysis.

### 4. Exploratory Data Analysis

Exploratory analysis was conducted using the training dataset to investigate:

- Historical and future strikeout rate distributions.
- Year-to-year strikeout rate changes.
- Relationships between pitching metrics and future strikeout rates.
- Predictor correlations and potential multicollinearity.

![Target Correlations](reports/figures/target_correlations.png)

Historical strikeout rate exhibited the strongest individual correlation with future strikeout rate, followed by several swing-and-miss metrics.

### 5. Chronological Data Splitting

A chronological splitting strategy was implemented to simulate realistic forecasting conditions and prevent future-season information from entering model development.

| Dataset | Historical Seasons | Target Seasons | Observations |
| --- | --- | --- | ---: |
| Training | 2021–2023 | 2022–2024 | 838 |
| Validation | 2024 | 2025 | 278 |
| Testing | 2025 | 2026 | 272 |
| Total | 2021–2025 | 2022–2026 | 1,388 |

Model development and selection were performed using the training and validation datasets.

The 2026 test dataset was reserved for final out-of-sample evaluation.

## Statistical Models

Five primary models were developed to evaluate the incremental predictive value of additional pitching characteristics.

| Model | Description | Predictors |
| --- | --- | --- |
| M0 | Persistence Baseline | Historical K% |
| M1 | Simple Linear Regression | Historical K% |
| M2 | Traditional Regression | K%, BB%, age, workload, start rate |
| M3 | Advanced Regression | M2 plus whiff%, CSW%, chase% |
| M4 | Pitch Characteristics Regression | M3 plus four-seam velocity, usage, induced vertical break, and spin rate |

Ridge regression was also evaluated to investigate whether regularization could improve predictive performance and mitigate multicollinearity.

## Model Evaluation

Models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

MAE was selected as the primary model selection metric because it provides an interpretable measure of average prediction error in percentage points.

Lower MAE and RMSE values indicate better predictive accuracy.

### Validation Results

| Model | MAE (pp) | RMSE (pp) | R² |
| --- | ---: | ---: | ---: |
| M0: Persistence | 3.3135 | 4.2043 | 0.3946 |
| M1: Simple Regression | **2.9851** | 3.8356 | 0.4962 |
| M2: Traditional Regression | 3.0167 | 3.8601 | 0.4897 |
| M3: Advanced Regression | 2.9980 | 3.8302 | 0.4976 |
| M4: Pitch Characteristics | 3.0010 | **3.8027** | **0.5048** |

M1 achieved the lowest validation MAE and was selected as the primary forecasting model.

M4 was retained as a supplementary research model because it achieved the lowest validation RMSE and highest validation R².

### Final Out-of-Sample Test Results

The regression models were refitted using the combined training and validation datasets before being evaluated against the held-out 2026 test dataset.

| Model | MAE (pp) | RMSE (pp) | R² | MAE Improvement vs. Baseline |
| --- | ---: | ---: | ---: | ---: |
| M0: Persistence | 3.7676 | 4.6203 | 0.3428 | — |
| M1: Simple Regression | 3.3628 | 4.2236 | 0.4508 | 10.74% |
| M4: Pitch Characteristics | **3.1915** | **3.9728** | **0.5141** | **15.29%** |

![Final Test Model Comparison](reports/figures/final_test_comparison.png)

The advanced model reduced test MAE by approximately 5.09% relative to simple linear regression.

Although M4 achieved stronger test performance, M1 remains the validation-selected primary model. The test results were not used to retroactively change the model selection procedure.

### Actual vs. Predicted Strikeout Rates

![Actual vs Predicted Strikeout Rates](reports/figures/final_actual_vs_predicted.png)

## Prediction Error Analysis

Model performance was evaluated across four historical pitcher characteristics:

- Pitching role
- Age
- Historical workload
- Historical strikeout rate

M4 achieved lower MAE than M1 across all 14 evaluated subgroups in the held-out test dataset.

At the individual pitcher level, M4 produced more accurate predictions for 153 of 272 pitchers (56.25%).

### Performance by Pitching Role

| Pitching Role | Observations | M1 MAE (pp) | M4 MAE (pp) |
| --- | ---: | ---: | ---: |
| Reliever | 116 | 3.6870 | 3.6177 |
| Hybrid | 26 | 3.1775 | 2.8617 |
| Starter | 130 | 3.1107 | 2.8772 |

![Prediction Error by Pitching Role](reports/figures/error_by_pitching_role.png)

Relievers exhibited greater prediction errors than starters and hybrid pitchers across all evaluated models.

### Performance by Historical Workload

![Prediction Error by Workload](reports/figures/error_by_workload.png)

Pitchers with fewer than 400 historical batters faced were more difficult to predict, highlighting the potential importance of historical sample size.

### Performance by Historical Strikeout Rate

![Prediction Error by Historical Strikeout Rate](reports/figures/error_by_strikeout_rate.png)

For pitchers with historical strikeout rates of at least 30%, M4 reduced MAE by approximately 39.02% relative to the persistence baseline.

This finding illustrates the importance of accounting for regression toward the mean when evaluating exceptionally high historical strikeout rates.

Subgroup results are descriptive and should not be interpreted as independent tests of statistical significance.

## 2027 MLB Pitcher Projections

Following final out-of-sample evaluation, the forecasting models were refitted using all 1,388 available historical pitcher-season pairs.

The final models generated prospective 2027 strikeout rate projections for 343 pitchers.

[View All 2027 Pitcher Projections](reports/pitcher_projections_2027.csv)

### Example Projections

| Pitcher | 2026 K% | 2027 M1 K% | 2027 M4 K% |
| --- | ---: | ---: | ---: |
| Mason Miller | 47.43% | 39.70% | 40.67% |
| Jacob Misiorowski | 37.89% | 32.88% | 34.86% |
| Andrés Muñoz | 37.08% | 32.30% | 33.88% |
| Sam Bachman | 22.58% | 21.92% | 25.28% |
| Victor Vodnik | 16.54% | 17.60% | 20.60% |
| Jack Kochanowicz | 15.88% | 17.13% | 19.77% |

These projections represent model estimates rather than guaranteed future outcomes.

## Breakout and Regression Candidate Identification

An exploratory screening framework was developed to identify pitchers whose advanced model projections suggest meaningful improvement or decline.

### Screening Criteria

**Priority Breakout Candidates**

- M4 projects an improvement of at least 2 percentage points relative to historical K%.
- M4 projects a strikeout rate at least 1.5 percentage points higher than M1.

**Priority Regression Candidates**

- M4 projects a decline of at least 2 percentage points relative to historical K%.
- M4 projects a strikeout rate at least 1.5 percentage points lower than M1.

### Priority Breakout Candidates

| Pitcher | 2026 K% | M4 Projected K% | Projected Change (pp) |
| --- | ---: | ---: | ---: |
| Victor Vodnik | 16.54% | 20.60% | +4.06 |
| Jack Kochanowicz | 15.88% | 19.77% | +3.89 |
| Sam Bachman | 22.58% | 25.28% | +2.70 |
| Kyle Finnegan | 17.41% | 20.04% | +2.63 |
| Grant Holmes | 17.91% | 20.10% | +2.18 |
| Grayson Rodriguez | 19.14% | 21.31% | +2.16 |
| Luinder Avila | 19.74% | 21.76% | +2.02 |

[View Priority Breakout Candidates](reports/priority_breakout_candidates.csv)

[View Priority Regression Candidates](reports/priority_regression_candidates.csv)

![2027 Pitcher Candidate Map](reports/figures/candidate_map_2027.png)

The screening framework identified seven priority breakout candidates and twelve priority regression candidates.

These classifications are intended to prioritize further scouting and research rather than establish definitive predictions of player improvement or decline.

## Baseball Operations Applications

Potential applications of this research include:

- Identifying pitchers for further scouting and player evaluation.
- Supporting preliminary offseason player acquisition research.
- Identifying pitchers whose advanced metrics differ from historical outcomes.
- Evaluating potential pitcher development opportunities.
- Providing additional context for traditional performance statistics.
- Prioritizing further investigation of potential breakout and regression candidates.

The models are intended to complement scouting, coaching, biomechanical analysis, and medical evaluations rather than replace them.

## Repository Structure

```text
mlb-strikeout-rate-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── database/
├── docs/
│   └── model_selection.md
├── models/
├── notebooks/
├── reports/
│   ├── figures/
│   ├── MLB_Strikeout_Rate_Research_Report.pdf
│   ├── final_test_results.csv
│   ├── final_test_predictions.csv
│   ├── subgroup_error_analysis.csv
│   ├── pitcher_projections_2027.csv
│   ├── priority_breakout_candidates.csv
│   └── priority_regression_candidates.csv
├── sql/
│   └── create_modeling_dataset.sql
├── src/
│   ├── verify_environment.py
│   ├── sql_practice.py
│   ├── inspect_data.py
│   ├── prepare_data.py
│   ├── build_database.py
│   ├── create_modeling_dataset.py
│   ├── exploratory_analysis.py
│   ├── correlation_analysis.py
│   ├── baseline_models.py
│   ├── regression_models.py
│   ├── model_diagnostics.py
│   ├── final_evaluation.py
│   ├── generate_projections.py
│   ├── analyze_candidates.py
│   └── analyze_prediction_errors.py
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### Environment

This project was developed and tested using:

- Python 3.14.3
- macOS
- SQLite 3.50.4
- Visual Studio Code
- Git and GitHub

All third-party Python dependencies and their exact versions are recorded in `requirements.txt`.

### 1. Clone the Repository

```bash
git clone https://github.com/ZackAJ25/mlb-strikeout-rate-prediction.git
cd mlb-strikeout-rate-prediction
```

### 2. Create a Virtual Environment

```bash
python3.14 -m venv .venv
```

### 3. Activate the Virtual Environment

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### 5. Verify the Environment

```bash
python src/verify_environment.py
```

The verification script uses synthetic data and does not require external datasets.

## Reproducing the Research

Raw datasets, processed datasets, generated databases, and serialized model artifacts are excluded from version control.

The original Statcast datasets must be obtained and placed in `data/raw/` before executing the research pipeline.

Once the required raw datasets are available, execute the following scripts from the project root.

### Data Preparation and Database Construction

```bash
python src/inspect_data.py
python src/prepare_data.py
python src/build_database.py
python src/create_modeling_dataset.py
```

### Exploratory Data Analysis

```bash
python src/exploratory_analysis.py
python src/correlation_analysis.py
```

### Statistical Modeling and Diagnostics

```bash
python src/baseline_models.py
python src/regression_models.py
python src/model_diagnostics.py
```

### Final Evaluation and Prospective Forecasting

```bash
python src/final_evaluation.py
python src/generate_projections.py
python src/analyze_candidates.py
python src/analyze_prediction_errors.py
```

Generated research outputs are saved in the `reports/` and `reports/figures/` directories.

Published reports and visualizations can be reviewed without executing the pipeline.

## Research Limitations

- The analysis covers a limited number of MLB seasons.
- Historical workload requirements exclude pitchers with limited MLB experience.
- Target-season eligibility requirements introduce potential selection and survivorship bias.
- Pitcher injuries, availability, mechanical adjustments, and role changes are not explicitly modeled.
- Four-seam fastball characteristics do not fully represent a pitcher's entire repertoire.
- Correlated predictors may reduce the interpretability of individual regression coefficients.
- Stuff+ was considered during initial research planning but was not included in the final analysis.
- Individual prediction intervals were not constructed.
- Candidate screening thresholds are exploratory and do not establish statistical significance.
- Subgroup findings may reflect overlapping pitcher characteristics and confounding variables.
- Prospective 2027 projections cannot be evaluated until actual outcomes become available.

## Future Research

Potential extensions include:

- Incorporating Stuff+, Location+, and Pitching+ metrics.
- Expanding pitch-quality analysis to complete pitching repertoires.
- Incorporating multi-season performance histories.
- Developing workload-adjusted and role-specific models.
- Investigating nonlinear aging curves.
- Evaluating gradient boosting and other nonlinear modeling techniques.
- Implementing rolling-origin cross-validation.
- Constructing calibrated prediction intervals.
- Incorporating injury history and pitcher availability.
- Evaluating prospective forecasts against realized 2027 outcomes.

## Conclusion

Historical strikeout rate provides a strong foundation for forecasting future MLB pitcher strikeout performance.

Regression modeling improved predictive accuracy relative to historical persistence, while the addition of advanced pitching characteristics demonstrated further potential predictive value in the held-out 2026 test dataset.

The results illustrate how statistical modeling, advanced pitching data, and baseball domain knowledge can be combined to support player evaluation and baseball operations research.

## Project Status

Core statistical analysis and research report completed.

Prospective 2027 forecasts remain pending evaluation against future outcomes.

## Author

**Zack Johnson**

Mathematics Student | McKendree University

Collegiate Baseball Pitcher

Research Interests: Baseball Research & Development, Statistical Modeling, Sports Analytics, Player Evaluation, and Predictive Modeling.

[GitHub Profile](https://github.com/ZackAJ25)
