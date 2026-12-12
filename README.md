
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

## Environment Requirements

This project was developed and tested using the following
environment:

- Python 3.14.3
- macOS
- SQLite 3.50.4
- Visual Studio Code
- Git and GitHub

All third-party Python dependencies and their exact versions
are recorded in `requirements.txt`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ZackAJ25/mlb-strikeout-rate-prediction.git
cd mlb-strikeout-rate-prediction
```

### 2. Create a virtual environment

```bash
python3.14 -m venv .venv
```

### 3. Activate the virtual environment

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install project dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Verify dependency compatibility

```bash
python -m pip check
```

## Environment Verification

To verify that the research environment is configured
correctly, execute the following command from the
project root:

```bash
python src/verify_environment.py
```

The verification script performs the following checks:

- Imports required Python research libraries.
- Displays Python, package, and SQLite versions.
- Performs descriptive statistical calculations using NumPy.
- Creates and manipulates a pandas DataFrame.
- Calculates individual and aggregate pitcher strikeout rates.
- Creates a temporary in-memory SQLite database.
- Imports pitching data into a SQL table.
- Executes SQL retrieval and filtering queries.

The script uses synthetic pitching data and does not require
external data downloads.

Successful execution concludes with:

```text
Environment verification completed successfully.
```

The environment was tested on macOS using Python 3.14.3.
Compatibility with other operating systems and Python
versions has not yet been verified.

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