
"""Shared feature engineering for Part B and the Retention Copilot."""

import pandas as pd


CUTOFF_DATE = pd.Timestamp("2026-03-31")


NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(subscribers, recharges, cutoff_date=CUTOFF_DATE):
    """Build the Part B feature dataset from subscriber and recharge data."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    cutoff_date = pd.Timestamp(cutoff_date)
    start_date = (
        cutoff_date - pd.DateOffset(months=6)
        + pd.Timedelta(days=1)
    )

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges["status"] = (
        recharges["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Exclude transactions after the prediction cutoff.
    recharges = recharges[
        recharges["recharge_date"] <= cutoff_date
    ].copy()

    # Calculate successful and failed recharge counts.
    recent_recharges = recharges[
        (recharges["recharge_date"] >= start_date)
        & (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    recharge_counts = (
        recent_recharges
        .groupby("subscriber_id")
        .agg(
            n_success_6m=("status", lambda x: (x == "success").sum()),
            n_failed_6m=("status", lambda x: (x == "failed").sum())
        )
        .reset_index()
    )

    # Calculate days since the last successful recharge.
    successful_recharges = recharges[
        recharges["status"] == "success"
    ].copy()

    last_success = (
        successful_recharges
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index(name="last_success_date")
    )

    last_success["recency_days"] = (
        cutoff_date - last_success["last_success_date"]
    ).dt.days

    # Merge recharge features into subscriber records.
    features = subscribers.merge(
        recharge_counts,
        on="subscriber_id",
        how="left"
    )

    features = features.merge(
        last_success[["subscriber_id", "recency_days"]],
        on="subscriber_id",
        how="left"
    )

    # No recharge activity means zero counts.
    features[["n_success_6m", "n_failed_6m"]] = (
        features[["n_success_6m", "n_failed_6m"]].fillna(0)
    )

    selected_columns = (
        ["subscriber_id"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + ["churned"]
    )

    model_data = features[selected_columns].copy()

    for column in NUMERIC_FEATURES:
        model_data[column] = pd.to_numeric(
            model_data[column],
            errors="coerce"
        )

    return model_data
