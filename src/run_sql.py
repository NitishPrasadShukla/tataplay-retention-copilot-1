
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

# Read all four SQL queries
sql_text = SQL_PATH.read_text(encoding="utf-8")

# Split queries using semicolons
queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

# Connect to database
conn = sqlite3.connect(DB_PATH)

query_names = [
    "Q1: Successful recharge revenue by plan",
    "Q2: Subscribers who never successfully recharged",
    "Q3: Subscriber tenure ranking by city",
    "Q4: TP00010 successful recharge running total"
]

print("SQL QUERY RESULTS")
print("=" * 60)

for i, query in enumerate(queries):
    result = pd.read_sql_query(query, conn)

    print(f"\n{query_names[i]}")
    print("-" * 60)
    print("Rows returned:", len(result))
    print(result.head(10).to_string(index=False))

    if i == 2:
        print("\nTotal ranked subscribers:", len(result))

    if i == 3 and not result.empty:
        print(
            "\nFinal running total:",
            result["running_total_inr"].iloc[-1]
        )

conn.close()

print("\nSQL execution completed!")
