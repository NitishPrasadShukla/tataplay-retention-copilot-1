
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "splits"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_val = pd.read_csv(SPLIT_DIR / "X_val.csv")
X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")

y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze()
y_val = pd.read_csv(SPLIT_DIR / "y_val.csv").squeeze()
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze()

# --------------------------------------------------
# 3. Identify feature types
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# --------------------------------------------------
# 4. Preprocessing pipelines
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# --------------------------------------------------
# 5. Define models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

# --------------------------------------------------
# 6. Train and evaluate models
# --------------------------------------------------

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    # Validation probabilities
    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Default classification threshold
    val_predictions = (val_probabilities >= 0.5).astype(int)

    results.append({
        "model": model_name,
        "accuracy": accuracy_score(y_val, val_predictions),
        "precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_val, val_probabilities)
    })

    trained_models[model_name] = pipeline

    print("Validation ROC-AUC:",
          round(results[-1]["roc_auc"], 4))

# --------------------------------------------------
# 7. Compare models
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
)

print("\nMODEL COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))

# --------------------------------------------------
# 8. Save validation scores and trained models
# --------------------------------------------------

results_df.to_csv(
    OUTPUT_DIR / "validation_scores.csv",
    index=False
)

joblib.dump(
    trained_models,
    OUTPUT_DIR / "trained_models.joblib"
)

print("\nSaved:")
print("outputs/validation_scores.csv")
print("outputs/trained_models.joblib")

print("\nModel training completed!")
