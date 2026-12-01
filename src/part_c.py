
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Evaluate K values from 2 to 8
results = []

print("\nK-MEANS CLUSTER EVALUATION")
print("=" * 65)

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette_score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.3f}"
    )

# Save results
scores = pd.DataFrame(results)
scores.to_csv("outputs/kmeans_scores.csv", index=False)

print("\nSaved: outputs/kmeans_scores.csv")
print("\nK-means evaluation completed!")
