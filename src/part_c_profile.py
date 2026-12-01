
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# --------------------------------------------------
# 2. STANDARDIZE FEATURES AND FIT K-MEANS
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# --------------------------------------------------
# 3. PROFILE EACH SEGMENT
# --------------------------------------------------

profile = df.groupby("segment_id").agg(
    segment_size=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_weekly_hours=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

# --------------------------------------------------
# 4. NAME THE SEGMENTS
# --------------------------------------------------

# Highest churn rate = At-Risk
at_risk_id = profile.loc[
    profile["churn_rate"].idxmax(), "segment_id"
]

# Highest average recharge = Premium
premium_id = profile.loc[
    profile["avg_monthly_recharge"].idxmax(), "segment_id"
]

segment_names = {}

for _, row in profile.iterrows():
    sid = row["segment_id"]

    if sid == at_risk_id:
        segment_names[sid] = "At-Risk"
    elif sid == premium_id:
        segment_names[sid] = "Premium"

# Give the remaining two segments descriptive names
remaining = profile[
    ~profile["segment_id"].isin([at_risk_id, premium_id])
].sort_values("avg_tenure", ascending=False)

other_names = ["Loyal Viewers", "Casual Viewers"]

for (_, row), name in zip(remaining.iterrows(), other_names):
    segment_names[row["segment_id"]] = name

profile["segment_name"] = profile["segment_id"].map(segment_names)

# --------------------------------------------------
# 5. DISPLAY SEGMENT PROFILE
# --------------------------------------------------

print("\nCUSTOMER SEGMENT PROFILE")
print("=" * 90)

print(
    profile[
        [
            "segment_id",
            "segment_name",
            "segment_size",
            "avg_tenure",
            "avg_weekly_hours",
            "avg_monthly_recharge",
            "churn_rate"
        ]
    ].round(2).to_string(index=False)
)

print("\nSEGMENT INTERPRETATION")
print("-" * 90)

for _, row in profile.iterrows():
    print(
        f"\n{row['segment_name']} (Segment {row['segment_id']}):"
    )
    print(f"Customers: {int(row['segment_size'])}")
    print(f"Average churn rate: {row['churn_rate']:.2f}%")

# --------------------------------------------------
# 6. ASSIGN A NEW SUBSCRIBER
# --------------------------------------------------

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[features])

distances = kmeans.transform(new_scaled)[0]
predicted_segment = kmeans.predict(new_scaled)[0]

print("\nNEW SUBSCRIBER ASSIGNMENT")
print("=" * 90)

print("Subscriber details:")
print(new_subscriber.to_string(index=False))

print("\nDistance from each cluster centroid:")

for sid, distance in enumerate(distances):
    print(
        f"Segment {sid} ({segment_names[sid]}): "
        f"{distance:.4f}"
    )

print("\nNearest segment:")
print(f"Segment ID: {predicted_segment}")
print(f"Segment name: {segment_names[predicted_segment]}")
print(f"Nearest distance: {distances[predicted_segment]:.4f}")

# --------------------------------------------------
# 7. SAVE ALL SUBSCRIBER SEGMENTS
# --------------------------------------------------

df["segment_name"] = df["segment_id"].map(segment_names)

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments.to_csv("outputs/segments.csv", index=False)

print("\nSaved: outputs/segments.csv")
print("Total assigned subscribers:", len(segments))
print("\nSegmentation completed!")
