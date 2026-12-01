
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "splits"
OUTPUT_DIR = BASE_DIR / "outputs"

# Load validation data
X_val = pd.read_csv(SPLIT_DIR / "X_val.csv")
y_val = pd.read_csv(SPLIT_DIR / "y_val.csv").squeeze()

# Load trained models
trained_models = joblib.load(
    OUTPUT_DIR / "trained_models.joblib"
)

# Business costs
FN_COST = 1200
FP_COST = 300

results = []

print("BUSINESS COST THRESHOLD OPTIMIZATION")
print("=" * 65)

for model_name, model in trained_models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in np.arange(0.05, 0.96, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        total_cost = (
            fn * FN_COST + fp * FP_COST
        )

        results.append({
            "model": model_name,
            "threshold": round(float(threshold), 2),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "total_cost_inr": int(total_cost)
        })

# Create results table
results_df = pd.DataFrame(results)

# Save complete threshold analysis
results_df.to_csv(
    OUTPUT_DIR / "threshold_analysis.csv",
    index=False
)

# Find the model and threshold with minimum cost
best_result = results_df.sort_values(
    ["total_cost_inr", "model", "threshold"],
    ascending=[True, True, False]
).iloc[0]

selected = {
    "model": best_result["model"],
    "threshold": float(best_result["threshold"]),
    "validation_cost_inr": int(
        best_result["total_cost_inr"]
    ),
    "false_negatives": int(best_result["FN"]),
    "false_positives": int(best_result["FP"])
}

# Save selected model configuration
with open(
    OUTPUT_DIR / "selected_threshold.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(selected, file, indent=4)

print("\nBEST MODEL AND THRESHOLD")
print("-" * 65)

for key, value in selected.items():
    print(f"{key}: {value}")

print("\nSaved:")
print("outputs/threshold_analysis.csv")
print("outputs/selected_threshold.json")

print("\nThreshold optimization completed!")
