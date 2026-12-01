
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load original datasets
# --------------------------------------------------

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")

print("Original subscriber rows:", len(subscribers))
print("Original recharge rows:", len(recharges))

# --------------------------------------------------
# 2. Clean subscribers
# --------------------------------------------------

# Remove exact duplicate rows
duplicate_subscriber_count = int(subscribers.duplicated().sum())
subscribers = subscribers.drop_duplicates().copy()

# Standardize city names
city_map = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(city_map)
)

# Standardize auto-renew values
renew_map = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(renew_map)
)

# Convert invalid ages to missing values
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

# Keep other missing values unchanged
subscribers["payment_mode"] = (
    subscribers["payment_mode"].replace(r"^\s*$", pd.NA, regex=True)
)

# Save cleaned subscribers
subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv", index=False
)

# --------------------------------------------------
# 3. Clean recharges
# --------------------------------------------------

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove recharges belonging to unknown subscribers
known_ids = set(subscribers["subscriber_id"])

unknown_mask = ~recharges["subscriber_id"].isin(known_ids)
unknown_count = int(unknown_mask.sum())

recharges = recharges.loc[~unknown_mask].copy()

# Standardize recharge status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers[
    ["subscriber_id", "monthly_recharge_inr"]
]

recharges = recharges.merge(
    monthly_amounts,
    on="subscriber_id",
    how="left",
    validate="many_to_one"
)

invalid_amount_count = int(recharges["amount_inr"].isna().sum())

recharges.loc[
    recharges["amount_inr"].isna(),
    "amount_inr"
] = recharges.loc[
    recharges["amount_inr"].isna(),
    "monthly_recharge_inr"
]

recharges = recharges.drop(
    columns=["monthly_recharge_inr"]
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# Save cleaned recharges
recharges.to_csv(
    CLEAN_DIR / "recharges.csv", index=False
)

# --------------------------------------------------
# 4. Save plans
# --------------------------------------------------

plans.to_csv(
    CLEAN_DIR / "plans.csv", index=False
)

# --------------------------------------------------
# 5. Print cleaning summary
# --------------------------------------------------

print("\nCLEANING SUMMARY")
print("-" * 45)

print("Clean subscribers:", len(subscribers))
print("Clean recharges:", len(recharges))
print("Plans:", len(plans))

print("Duplicate subscribers removed:", duplicate_subscriber_count)
print("Unknown subscriber recharge rows removed:", unknown_count)
print("Invalid recharge amounts reconstructed:", invalid_amount_count)

print("\nCity counts:")
print(subscribers["city"].value_counts().sort_index())

print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts(dropna=False))

print("\nMissing subscriber values:")
print(subscribers.isna().sum())

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

print("\nSuccessful recharge revenue:")
successful_revenue = recharges.loc[
    recharges["status"] == "success",
    "amount_inr"
].sum()

print(f"INR {successful_revenue:,.2f}")

print("\nPart A cleaning completed.")
