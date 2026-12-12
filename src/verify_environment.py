"""
File: verify_environment.py
Author: Zack Johnson
Description: Verifies Python research dependencies,
             numerical computations, and SQLite functionality
             for the MLB strikeout rate prediction project.
"""

# Standard library imports
import sys
import sqlite3
from importlib.metadata import version

# Third-party library imports
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import matplotlib
import seaborn as sns
import pybaseball
import cryptography
import ipykernel
import pytest

# Display Python and package versions
print("MLB Strikeout Rate Prediction")
print("Environment Verification")
print("-" * 40)

print(f"Python: {sys.version.split()[0]}")
print(f"NumPy: {np.__version__}")
print(f"pandas: {pd.__version__}")
print(f"SciPy: {scipy.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"statsmodels: {statsmodels.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")
print(f"Seaborn: {sns.__version__}")
print(f"pybaseball: {version('pybaseball')}")
print(f"Cryptography: {cryptography.__version__}")
print(f"Jupyter: {version('jupyter')}")
print(f"ipykernel: {ipykernel.__version__}")
print(f"pytest: {pytest.__version__}")
print(f"SQLite: {sqlite3.sqlite_version}")

print("-" * 40)

# NumPy verification
print("\nNumPy Verification")
print("-" * 40)

strikeout_rates = np.array([0.225, 0.278, 0.312, 0.196, 0.249])

mean_k = np.mean(strikeout_rates)
min_k = np.min(strikeout_rates)
max_k = np.max(strikeout_rates)
std_k = np.std(strikeout_rates)

print(f"Mean K%: {mean_k:.2%}")
print(f"Min K%: {min_k:.2%}")
print(f"Max K%: {max_k:.2%}")
print(f"Standard Deviation: {std_k * 100:.2f} percentage points")

# pandas verification
print("\npandas Verification")
print("-" * 40)

pitching_data = {
    "pitcher": ["Pitcher A", "Pitcher B", "Pitcher C",
                "Pitcher D", "Pitcher E"],
    "strikeouts": [45, 139, 78, 49, 249],
    "batters_faced": [200, 500, 250, 250, 1000]
}

df = pd.DataFrame(pitching_data)

df["k_rate"] = df["strikeouts"] / df["batters_faced"]

print(df)

average_k = df["k_rate"].mean()
aggregate_k = df["strikeouts"].sum() / df["batters_faced"].sum()

print(f"\nAverage pitcher K%: {average_k:.2%}")
print(f"Aggregate K%: {aggregate_k:.2%}")

# SQLite verification
print("\nSQLite Verification")
print("-" * 40)

# Create a temporary in-memory database
connection = sqlite3.connect(":memory:")

# Import the DataFrame into a SQL table
df.to_sql(
    "pitchers",
    connection,
    index=False,
    if_exists="replace"
)

# Retrieve all pitcher records
query = """
SELECT *
FROM pitchers;
"""

results = pd.read_sql_query(query, connection)

print("\nAll pitcher records:")
print(results)

# Retrieve pitchers with a strikeout rate of at least 25%
high_k_query = """
SELECT *
FROM pitchers
WHERE k_rate >= 0.25;
"""

high_k_pitchers = pd.read_sql_query(
    high_k_query, connection
)

print("\nPitchers with K% >= 25%:")
print(high_k_pitchers)

# Close the database connection
connection.close()

print("\nEnvironment verification completed successfully.")
