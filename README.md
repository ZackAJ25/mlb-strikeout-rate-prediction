
# Predicting MLB Pitcher Strikeout Rates Using Advanced Pitching Metrics

## Project Overview

This research project investigates the predictive value of Stuff+ and other advanced pitching metrics in forecasting future Major League Baseball pitcher strikeout rates (K%).

The objective is to develop a reproducible statistical modeling pipeline that evaluates whether advanced pitch-quality metrics improve strikeout rate predictions beyond traditional pitching statistics and historical performance.

By combining baseball domain knowledge, statistical analysis, and programming, this project aims to generate insights relevant to player evaluation, scouting, and pitcher development.

## Research Questions

1. How accurately can future MLB pitcher strikeout rates be predicted using historical pitching metrics?
2. Does Stuff+ provide incremental predictive value beyond historical strikeout rate?
3. Which pitching characteristics are most useful for predicting future strikeout performance?
4. Can statistical models identify potential breakout or regression candidates?

## Planned Methodology

### Data Collection
- Collect historical MLB pitching statistics from FanGraphs.
- Collect advanced pitching metrics from Baseball Savant.
- Organize observations at the pitcher-season level.

### Database Management
- Construct a relational SQLite database.
- Use SQL to query, filter, and join historical pitching data.
- Validate data integrity and consistency.

### Data Processing and Exploratory Analysis
- Clean and standardize historical datasets.
- Address missing values and duplicate observations.
- Construct future-season strikeout rate targets.
- Analyze distributions, correlations, and relationships between pitching metrics.

### Statistical Modeling
- Establish a historical strikeout rate baseline.
- Develop simple and multiple linear regression models.
- Evaluate the incremental predictive value of advanced pitching metrics.
- Investigate model coefficients and statistical assumptions.

### Model Evaluation
- Implement chronological training, validation, and testing splits.
- Prevent data leakage between historical predictors and future outcomes.
- Compare models using MAE, RMSE, and R-squared.
- Evaluate prediction errors and model limitations.

### Baseball Applications
- Generate future-season strikeout rate projections.
- Identify potential breakout and regression candidates.
- Communicate findings through visualizations and a research report.

## Planned Data Sources

- [FanGraphs](https://www.fangraphs.com/)
- [Baseball Savant](https://baseballsavant.mlb.com/)

## Technologies

- Python
- SQL
- SQLite
- pandas
- NumPy
- scikit-learn
- statsmodels
- Matplotlib
- Git and GitHub

## Project Structure

| Directory | Description |
| --- | --- |
| `data/raw/` | Original historical datasets |
| `data/processed/` | Cleaned and transformed datasets |
| `database/` | Generated SQLite database |
| `sql/` | Database schemas and SQL queries |
| `src/` | Python source code |
| `notebooks/` | Exploratory data analysis |
| `models/` | Generated statistical model artifacts |
| `reports/` | Research findings and visualizations |
| `tests/` | Automated tests |
| `docs/` | Research methodology and data documentation |

## Project Status

**In Development**

This project is currently in the research and development stage. Model results, visualizations, conclusions, and reproducibility instructions will be added as the analysis progresses.

## Author

**Zack Johnson**

Mathematics Student | McKendree University

Collegiate Baseball Pitcher

Interests: Baseball Research & Development, Statistical Modeling, Sports Analytics, and Player Evaluation.