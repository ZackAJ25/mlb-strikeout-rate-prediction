
# Data Sources and Acquisition

## Primary Data Source

All historical pitching data used in this research project was obtained from MLB Baseball Savant.

- Website: https://baseballsavant.mlb.com/
- Custom Leaderboard: https://baseballsavant.mlb.com/leaderboard/custom
- Data provider: Major League Baseball (MLB)
- Data type: Season-level pitching statistics and Statcast metrics
- Seasons: 2021–2026
- Original data collection date: December 11, 2026

## Required Raw Datasets

The research pipeline requires six annual CSV files.

| Season | Required Filename |
| --- | --- |
| 2021 | savant_pitching_2021.csv |
| 2022 | savant_pitching_2022.csv |
| 2023 | savant_pitching_2023.csv |
| 2024 | savant_pitching_2024.csv |
| 2025 | savant_pitching_2025.csv |
| 2026 | savant_pitching_2026.csv |

All files must be placed in the `data/raw/` directory.

## Data Acquisition

1. Navigate to MLB Baseball Savant.
2. Open the Custom Leaderboard.
3. Select pitching statistics.
4. Select the desired MLB season.
5. Configure the leaderboard to include the required traditional and advanced pitching metrics.
6. Avoid qualified-pitcher-only filtering that would exclude pitchers meeting the research workload requirements.
7. Export the leaderboard as a CSV file.
8. Rename the downloaded file according to the required filename convention.
9. Move the file into `data/raw/`.
10. Repeat for each season from 2021 through 2026.

The same statistical columns must be exported for every season.

## Required Statistical Categories

The historical datasets contain statistics from the following categories:

### Player Identification

- Player ID
- Player name
- Season
- Age

### Traditional Pitching Statistics

- Batters faced
- Strikeouts
- Strikeout percentage
- Walk percentage
- Games and games started

### Advanced Pitching Metrics

- Whiff percentage
- Chase percentage
- Chase whiff percentage
- Zone whiff percentage
- Zone swing percentage
- Swing percentage
- Swinging strike rate
- Called strike rate
- Called strike plus whiff rate
- First strike percentage
- Edge percentage
- Meatball percentage
- Pitches per batter
- Expected weighted on-base average (xwOBA)

### Four-Seam Fastball Characteristics

- Pitch usage percentage
- Average velocity
- Spin rate
- Horizontal break
- Induced vertical break

Some analytical variables are derived during data preparation rather than directly imported under these names.

The source code in `src/prepare_data.py` defines the exact raw column requirements and feature transformations.

## Data Preparation

The data preparation pipeline performs the following operations:

- Loads annual CSV files.
- Verifies season identifiers.
- Checks column consistency across seasons.
- Combines historical observations.
- Validates player identifiers.
- Checks for duplicate pitcher-season observations.
- Standardizes statistical variables.
- Constructs analytical pitching features.
- Validates strikeout rate calculations.
- Exports processed historical datasets.

## Modeling Eligibility Requirements

A pitcher-season observation qualifies for the supervised learning dataset when:

- The pitcher faced at least 200 batters in the historical season.
- The pitcher faced at least 100 batters in the subsequent target season.
- Both observations belong to the same pitcher.
- The historical and target seasons are consecutive.
- The target strikeout rate is valid.

The target variable is calculated as:

K% = Strikeouts / Batters Faced

## Dataset Summary

| Dataset | Target Seasons | Observations |
| --- | --- | ---: |
| Training | 2022–2024 | 838 |
| Validation | 2025 | 278 |
| Testing | 2026 | 272 |
| Total | 2022–2026 | 1,388 |

The final forecasting models generated prospective 2027 projections for 343 eligible pitchers.

## Data Storage and Version Control

Raw datasets, processed datasets, generated SQLite databases, and serialized model artifacts are excluded from Git version control.

These files can be generated locally using the documented research pipeline after obtaining the required source datasets.

Published research results, visualizations, projections, and the final research report are retained in the repository.

## Reproducibility

After obtaining the required CSV files, execute the following commands from the project root:

```bash
python src/inspect_data.py
python src/prepare_data.py
python src/build_database.py
python src/create_modeling_dataset.py
```

The remaining modeling and evaluation commands are documented in the main README.

## Data Limitations

- Baseball Savant may revise historical statistics after the original collection date.
- Updated source data may produce slightly different research results.
- Historical workload requirements exclude pitchers with limited MLB experience.
- Future-season workload requirements introduce potential selection and survivorship bias.
- Four-seam fastball characteristics do not fully represent complete pitching repertoires.
- Injury history and mechanical adjustments are not explicitly represented.
- Stuff+ was considered during initial research planning but was not included in the final analysis.

## Attribution

All original MLB pitching statistics and Statcast metrics are attributed to Major League Baseball and Baseball Savant.

The data processing, statistical modeling, visualizations, projections, and research interpretations were developed for this independent baseball analytics research project.
