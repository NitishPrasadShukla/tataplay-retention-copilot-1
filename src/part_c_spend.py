
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

# Only subscribers who have not churned
df = df[df["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = df[features]
y = df[target]

print("\nSPEND PREDICTION DATA")
print("=" * 65)
print("Non-churned subscribers:", len(df))
print("Features:", len(features))
print("Missing feature values:", X.isnull().sum().sum())
print("Missing target values:", y.isnull().sum())

# --------------------------------------------------
# 2. CORRELATION ANALYSIS
# --------------------------------------------------

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr = df[correlation_features].corr()

print("\nCORRELATION MATRIX")
print("=" * 65)
print(corr.round(3).to_string())

print("\nHIGH CORRELATIONS (ABSOLUTE VALUE > 0.9)")
print("-" * 65)

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        value = corr.iloc[i, j]

        if abs(value) > 0.9:
            print(
                f"{correlation_features[i]} vs "
                f"{correlation_features[j]}: {value:.3f}"
            )

# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN-TEST SPLIT")
print("=" * 65)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# --------------------------------------------------
# 4. DEFINE MODELS
# --------------------------------------------------

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ]),

    "Lasso": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(max_iter=10000))
    ])
}

results = []
fitted_models = {}

# --------------------------------------------------
# 5. TRAIN, TUNE AND EVALUATE
# --------------------------------------------------

for name, pipeline in models.items():

    print(f"\nTraining {name}...")

    if name == "Linear Regression":

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2"
        )

        pipeline.fit(X_train, y_train)
        best_cv_r2 = cv_scores.mean()
        best_alpha = "N/A"

    else:

        search = GridSearchCV(
            pipeline,
            param_grid={
                "model__alpha": alpha_values
            },
            cv=5,
            scoring="r2",
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        pipeline = search.best_estimator_
        best_cv_r2 = search.best_score_
        best_alpha = search.best_params_["model__alpha"]

    predictions = pipeline.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    results.append({
        "model": name,
        "best_alpha": best_alpha,
        "cv_r2": best_cv_r2,
        "test_r2": test_r2,
        "mae": mae,
        "rmse": rmse
    })

    fitted_models[name] = pipeline

# --------------------------------------------------
# 6. DISPLAY MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nREGRESSION MODEL COMPARISON")
print("=" * 90)
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "outputs/spend_model_results.csv",
    index=False
)

# --------------------------------------------------
# 7. LASSO ZERO COEFFICIENTS
# --------------------------------------------------

lasso_model = fitted_models["Lasso"].named_steps["model"]

print("\nLASSO COEFFICIENT ANALYSIS")
print("=" * 65)

lasso_coefficients = pd.DataFrame({
    "feature": features,
    "coefficient": lasso_model.coef_
})

print(lasso_coefficients.round(4).to_string(index=False))

zero_features = lasso_coefficients.loc[
    np.isclose(lasso_coefficients["coefficient"], 0),
    "feature"
].tolist()

print("\nFeatures with zero coefficients:")
print(zero_features)

# --------------------------------------------------
# 8. COEFFICIENT STABILITY ANALYSIS
# --------------------------------------------------

print("\nCOEFFICIENT STABILITY ANALYSIS")
print("=" * 65)

stability_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

lr_coefficients = []
ridge_coefficients = []

for random_state in range(5):

    sample_X = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    sample_y = y_train.loc[sample_X.index]

    # Linear Regression
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    lr_pipeline.fit(sample_X, sample_y)

    lr_coef = lr_pipeline.named_steps["model"].coef_

    lr_coefficients.append(
        lr_coef[stability_features.index("hours_watched_per_week")]
    )

    # Ridge with alpha=30
    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_pipeline.fit(sample_X, sample_y)

    ridge_coef = ridge_pipeline.named_steps["model"].coef_

    ridge_coefficients.append(
        ridge_coef[stability_features.index("hours_watched_per_week")]
    )

lr_std = np.std(lr_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("Linear Regression coefficients:", np.round(lr_coefficients, 4))
print("Ridge coefficients:", np.round(ridge_coefficients, 4))

print(f"\nLinear Regression population std: {lr_std:.4f}")
print(f"Ridge population std: {ridge_std:.4f}")

# --------------------------------------------------
# 9. SAVE BEST RIDGE MODEL
# --------------------------------------------------

best_ridge = fitted_models["Ridge"]

joblib.dump(
    best_ridge,
    "outputs/ridge_spend_model.joblib"
)

print("\nSaved: outputs/spend_model_results.csv")
print("Saved: outputs/ridge_spend_model.joblib")
print("\nSpend prediction completed!")
