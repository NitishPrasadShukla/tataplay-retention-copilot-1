
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. LOAD SAVED MODELS AND TEST DATA
# --------------------------------------------------

churn_artifact = joblib.load("outputs/churn_model.joblib")
spend_model = joblib.load("outputs/ridge_spend_model.joblib")

churn_model = churn_artifact["model"]

X_test = pd.read_csv("data/clean/splits/X_test.csv")
y_test = pd.read_csv("data/clean/splits/y_test.csv")

segments = pd.read_csv("outputs/segments.csv")

print("Models and test datasets loaded successfully.")

# --------------------------------------------------
# 2. RECOVER SUBSCRIBER IDS
# --------------------------------------------------

full_data = pd.read_csv("data/clean/model_features.csv")

subscriber_ids = full_data["subscriber_id"]
full_target = full_data["churned"]

_, test_subscriber_ids, _, reconstructed_y_test = train_test_split(
    subscriber_ids,
    full_target,
    test_size=0.20,
    random_state=42,
    stratify=full_target
)

# Verify that recovered test rows match saved test labels
assert reconstructed_y_test.reset_index(drop=True).equals(
    y_test["churned"].reset_index(drop=True)
), "Test split order does not match!"

test_subscriber_ids = test_subscriber_ids.reset_index(drop=True)

print("Subscriber IDs successfully recovered:", len(test_subscriber_ids))
print("Test split order verified successfully.")

# --------------------------------------------------
# 3. PREDICT CHURN PROBABILITY
# --------------------------------------------------

churn_probability = churn_model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 4. PREDICT NEXT-CYCLE RECHARGE
# --------------------------------------------------

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X_spend = X_test[spend_features]

predicted_recharge = spend_model.predict(X_spend)

# --------------------------------------------------
# 5. CALCULATE REVENUE AT RISK
# --------------------------------------------------

results = pd.DataFrame({
    "subscriber_id": test_subscriber_ids,
    "churn_probability": churn_probability,
    "predicted_next_recharge_inr": predicted_recharge,
    "churned": y_test["churned"].reset_index(drop=True)
})

results["revenue_at_risk_inr"] = (
    results["churn_probability"] *
    results["predicted_next_recharge_inr"]
)

# --------------------------------------------------
# 6. ADD CUSTOMER SEGMENT NAMES
# --------------------------------------------------

results = results.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Verify no missing segment assignments
assert results["segment_name"].notna().all(), (
    "Some subscribers have missing segment names!"
)

# --------------------------------------------------
# 7. SELECT TOP 15 PRIORITY SUBSCRIBERS
# --------------------------------------------------

priority = results.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15).copy()

priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# --------------------------------------------------
# 8. SAVE PRIORITY LIST
# --------------------------------------------------

priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print("=" * 110)

print(priority.round(2).to_string(index=False))

total_risk = priority["revenue_at_risk_inr"].sum()
actual_churned = int(priority["churned"].sum())

print("\nREVENUE AT RISK SUMMARY")
print("=" * 65)

print(f"Subscribers evaluated: {len(X_test)}")
print(f"Priority subscribers selected: {len(priority)}")
print(f"Total revenue at risk (Top 15): INR {total_risk:,.2f}")
print(f"Actually churned among Top 15: {actual_churned}/15")

print("\nOUTPUT VALIDATION")
print("-" * 65)
print("Priority rows:", len(priority))
print("Priority columns:", priority.columns.tolist())
print("Missing values:", priority.isnull().sum().sum())

assert len(priority) == 15
assert priority["subscriber_id"].is_unique
assert priority["segment_name"].notna().all()

print("\nSaved: outputs/retention_priority.csv")
print("\nRevenue-at-risk analysis completed!")
