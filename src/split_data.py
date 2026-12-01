
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "clean" / "model_features.csv"
OUTPUT_DIR = BASE_DIR / "data" / "clean" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load feature dataset
df = pd.read_csv(DATA_PATH)

# Separate features and target
X = df.drop(columns=["subscriber_id", "churned"])
y = df["churned"]

# First split: 80% development, 20% test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: 75% training, 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=42,
    stratify=y_dev
)

# Save splits
X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_val.to_csv(OUTPUT_DIR / "X_val.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_val.to_csv(OUTPUT_DIR / "y_val.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

# Display results
print("DATA SPLIT SUMMARY")
print("-" * 45)

for name, target_values in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:
    print(f"\n{name} dataset")
    print("Total rows:", len(target_values))
    print("Churned:", int((target_values == 1).sum()))
    print("Not churned:", int((target_values == 0).sum()))
    print("Churn rate:", round(target_values.mean() * 100, 2), "%")

print("\nAll datasets saved successfully!")

