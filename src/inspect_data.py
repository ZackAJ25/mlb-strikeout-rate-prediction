"""
Inspect historical MLB pitching datasets.

Author: Zack Johnson
"""

import pandas as pd
from pathlib import Path

file_path = Path("data/raw/savant_pitching_2025.csv")

df = pd.read_csv(file_path)

print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")

print("\nAvailable Columns:")
for column in df.columns:
    print(column)

print("\nFirst Five Records:")
print(df.head())

print("\nMissing Values:")
print(df.isna().sum())

# Check dataset size
print(f"\nTotal pitchers: {len(df)}")

# Verify the season
print("\nSeasons:")
print(df["year"].unique())

# Check for duplicate pitcher-season records
print("\nDuplicate pitcher-season records:")
print(df.duplicated(subset=["player_id", "year"]).sum())

# Inspect workload and strikeout rate distributions
print("\nSummary Statistics:")
print(df[["pa", "strikeout", "k_percent",
          "bb_percent", "whiff_percent"]].describe())

# Count pitchers meeting our workload requirements
print("\nPitchers with at least 100 BF:")
print((df["pa"] >= 100).sum())

print("\nPitchers with at least 200 BF:")
print((df["pa"] >= 200).sum())

# Verify how strikeout percentages are stored
print("\nStrikeout Rate Verification:")
print(df[["strikeout", "pa", "k_percent"]].head(10))