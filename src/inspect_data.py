
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

files = [
    "subscribers.csv",
    "recharges.csv",
    "plans.csv",
    "tickets.csv",
    "few_shot_examples.csv",
    "policy_eval.csv"
]

for filename in files:
    path = RAW_DIR / filename

    print("\n" + "=" * 70)
    print(f"FILE: {filename}")
    print("=" * 70)

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nDuplicate rows:", df.duplicated().sum())
