
import sqlite3
import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database location
DB_PATH = BASE_DIR / "data" / "tataplay.db"

# Clean CSV files
DATA_DIR = BASE_DIR / "data" / "clean"

# Connect to SQLite database
conn = sqlite3.connect(DB_PATH)

# Load cleaned CSV files into SQLite
tables = {
    "subscribers": "subscribers.csv",
    "recharges": "recharges.csv",
    "plans": "plans.csv"
}

for table_name, file_name in tables.items():
    file_path = DATA_DIR / file_name

    df = pd.read_csv(file_path)

    df.to_sql(
        table_name,
        conn,
        if_exists="replace",
        index=False
    )

    print(f"Loaded {len(df)} rows into {table_name}")

# Verify database tables
print("\nDATABASE VERIFICATION")
print("-" * 35)

cursor = conn.cursor()

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type='table'
    ORDER BY name
""")

for (table_name,) in cursor.fetchall():
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    count = cursor.fetchone()[0]
    print(f"{table_name}: {count} rows")

conn.close()

print("\nSQLite database created successfully!")
