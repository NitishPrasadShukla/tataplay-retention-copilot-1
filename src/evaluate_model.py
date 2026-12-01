
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Load test data
X_test = pd.read_csv("data/clean/splits/X_test.csv")
y_test = pd.read_csv("data/clean/splits/y_test.csv").squeeze()

# Load trained models and selected threshold
models = joblib.load("outputs/trained_models.joblib")

with open("outputs/selected_threshold.json", "r") as f:
    selected = json.load(f)

model_name = selected["model"]
threshold = selected["threshold"]

# Select the final model
model = models[model_name]

# Predict probabilities and apply selected threshold
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# Calculate metrics
tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

results = {
    "model": model_name,
    "threshold": threshold,
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1_score": f1_score(y_test, predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "business_cost_inr": int(fn * 1200 + fp * 300)
}

# Save final evaluation
pd.DataFrame([results]).to_csv(
    "outputs/test_scores.csv", index=False
)

# Save deployable model
joblib.dump(
    {
        "model": model,
        "threshold": threshold,
        "model_name": model_name
    },
    "outputs/churn_model.joblib"
)

print("\nFINAL TEST SET EVALUATION")
print("=" * 55)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nSaved:")
print("outputs/test_scores.csv")
print("outputs/churn_model.joblib")

print("\nFinal model evaluation completed!")

