
"""Part B: Shared feature engineering for churn prediction."""

import pandas as pd
from pathlib import Path

from src.features import build_features


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"

SUBSCRIBERS_PATH = DATA_DIR / "subscribers.csv"
RECHARGES_PATH = DATA_DIR / "recharges.csv"
OUTPUT_PATH = DATA_DIR / "model_features.csv"


def main():
    """Build, save and verify the churn model feature dataset."""

    print("PART B: FEATURE ENGINEERING")
    print("=" * 50)

    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    recharges = pd.read_csv(RECHARGES_PATH)

    model_data = build_features(subscribers, recharges)

    model_data.to_csv(OUTPUT_PATH, index=False)

    print("\nFEATURE ENGINEERING SUMMARY")
    print("-" * 50)

    print("Total subscribers:", len(model_data))
    print("Numerical features:", 12)
    print("Categorical features:", 4)

    print("\nChurn distribution:")
    print(model_data["churned"].value_counts().sort_index())

    print("\nMissing values:")
    print(model_data.isna().sum().to_string())

    print("\nRecharge feature summary:")
    print(
        model_data[
            ["n_success_6m", "n_failed_6m", "recency_days"]
        ].describe().round(2)
    )

    print("\nFeature dataset saved to:", OUTPUT_PATH)
    print("\nPart B feature engineering completed!")


if __name__ == "__main__":
    main()
