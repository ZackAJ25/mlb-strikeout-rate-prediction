"""
Introduction to SQL for baseball analytics.

Author: Zack Johnson
"""

import sqlite3
import pandas as pd

# Create a temporary SQLite database
connection = sqlite3.connect(":memory:")

# Create a cursor to execute SQL commands
cursor = connection.cursor()

# Create the pitchers table
cursor.execute("""
    CREATE TABLE pitchers (
        pitcher_id INTEGER PRIMARY KEY,
        player_name TEXT NOT NULL,
        team TEXT NOT NULL,
        strikeouts INTEGER,
        batters_faced INTEGER,
        stuff_plus REAL
    );
""")

print("Pitchers table created successfully.")

# Synthetic pitching data for SQL practice
pitchers = [
    (1, "Pitcher A", "CWS", 180, 650, 115.0),
    (2, "Pitcher B", "NYY", 220, 750, 125.0),
    (3, "Pitcher C", "LAD", 150, 700, 98.0),
    (4, "Pitcher D", "CWS", 195, 680, 118.0),
    (5, "Pitcher E", "BOS", 120, 600, 92.0),
    (6, "Pitcher F", "LAD", 240, 800, 130.0)
]

# Insert pitching records into the database
cursor.executemany("""
    INSERT INTO pitchers
    VALUES (?, ?, ?, ?, ?, ?);
""", pitchers)

connection.commit()

# Retrieve all pitching records
query = """
    SELECT *
    FROM pitchers;
"""

results = pd.read_sql_query(query, connection)

print("\nPitching Data:")
print(results)

# Calculate strikeout rate and rank pitchers
k_rate_query = """
    SELECT
        player_name,
        team,
        strikeouts,
        batters_faced,
        ROUND(100.0 * strikeouts / batters_faced, 2) AS k_pct
    FROM pitchers
    ORDER BY k_pct DESC;
"""

k_rate_results = pd.read_sql_query(k_rate_query, connection)

print("\nPitchers Ranked by Strikeout Rate:")
print(k_rate_results)

# Identify high-strikeout pitchers with strong Stuff+
high_stuff_query = """
    SELECT
        player_name,
        team,
        stuff_plus,
        ROUND(100.0 * strikeouts / batters_faced, 2) AS k_pct
    FROM pitchers
    WHERE stuff_plus >= 110
        AND 1.0 * strikeouts / batters_faced >= 0.28
        AND batters_faced >= 500
    ORDER BY stuff_plus DESC;
"""

high_stuff_results = pd.read_sql_query(
    high_stuff_query, connection
)

print("\nHigh Stuff+ and Strikeout Pitchers:")
print(high_stuff_results)

# Calculate team-level pitching statistics
team_query = """
    SELECT
        team,
        COUNT(*) AS pitcher_count,
        SUM(strikeouts) AS total_strikeouts,
        SUM(batters_faced) AS total_batters_faced,
        ROUND(AVG(stuff_plus), 2) AS avg_stuff_plus,
        ROUND(
            100.0 * SUM(strikeouts) / SUM(batters_faced),
            2
        ) AS team_k_pct
    FROM pitchers
    GROUP BY team
    ORDER BY team_k_pct DESC;
"""

team_results = pd.read_sql_query(team_query, connection)

print("\nTeam Pitching Statistics:")
print(team_results)

# Create a second table containing Statcast metrics
cursor.execute("""
    CREATE TABLE statcast_metrics (
        pitcher_id INTEGER PRIMARY KEY,
        avg_fastball_velocity REAL,
        whiff_rate REAL,
        chase_rate REAL
    );
""")

statcast_data = [
    (1, 95.2, 0.29, 0.32),
    (2, 97.1, 0.33, 0.35),
    (3, 92.8, 0.22, 0.27),
    (4, 96.3, 0.31, 0.34),
    (5, 91.5, 0.19, 0.25),
    (6, 98.2, 0.36, 0.37)
]

cursor.executemany("""
    INSERT INTO statcast_metrics
    VALUES (?, ?, ?, ?);
""", statcast_data)

connection.commit()

# Combine pitching and Statcast metrics
join_query = """
    SELECT
        p.pitcher_id,
        p.player_name,
        p.team,
        p.stuff_plus,
        ROUND(
            100.0 * p.strikeouts / p.batters_faced, 2
        ) AS k_pct,
        s.avg_fastball_velocity,
        s.whiff_rate,
        s.chase_rate
    FROM pitchers AS p
    INNER JOIN statcast_metrics AS s
        ON p.pitcher_id = s.pitcher_id
    ORDER BY k_pct DESC;
"""

joined_results = pd.read_sql_query(join_query, connection)

print("\nCombined Pitching and Statcast Data:")
print(joined_results.to_string(index=False))

connection.close()

print("\nSQL practice completed successfully.")