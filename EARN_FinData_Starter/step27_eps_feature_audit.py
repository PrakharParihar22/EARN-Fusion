
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step27")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    "outputs/step26/post_earnings_targets_PRELIMINARY.csv"
)

print("=== STEP 27: EPS FEATURE AUDIT ===")

required = [
    "symbol", "event_date", "entry_date",
    "eps", "eps_est", "split"
]

missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f"Missing fields: {missing}")

for col in ["eps", "eps_est"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

for col in ["event_date", "entry_date"]:
    df[col] = pd.to_datetime(
        df[col], errors="coerce"
    )

# Derived expectation-surprise features
df["eps_surprise_absolute"] = (
    df["eps"] - df["eps_est"]
)

# Sign-based feature; safe from division by zero
df["eps_surprise_sign"] = np.sign(
    df["eps_surprise_absolute"]
)

# A bounded normalization for experimental use.
# This is NOT a standard percentage surprise.
denominator = (
    df["eps"].abs() + df["eps_est"].abs()
)

df["eps_surprise_symmetric"] = np.where(
    denominator > 1e-8,
    df["eps_surprise_absolute"] / denominator,
    np.nan
)

# Numerical data-quality checks
df["missing_eps"] = (
    df[["eps", "eps_est"]].isna().any(axis=1)
)

df["near_zero_estimate"] = (
    df["eps_est"].abs() < 0.01
)

df["large_absolute_surprise"] = (
    df["eps_surprise_absolute"].abs() > 2
)

df["feature_needs_review"] = (
    df["missing_eps"]
    | df["near_zero_estimate"]
    | df["large_absolute_surprise"]
)

# Timestamp and accounting basis are not established
# by the Kaggle CSV.
df["estimate_timestamp_verified"] = False
df["eps_basis_verified"] = False
df["exact_release_timestamp_verified"] = False
df["point_in_time_verified"] = False
df["research_ready"] = False

# Check the entry date follows the event date
df["entry_after_event_date"] = (
    df["entry_date"] > df["event_date"]
)

print("Total preliminary samples:", len(df))
print("Companies:", df["symbol"].nunique())

print("\n=== NUMERICAL QUALITY ===")
print("Missing EPS:", int(df["missing_eps"].sum()))
print(
    "Near-zero estimates:",
    int(df["near_zero_estimate"].sum())
)
print(
    "Large absolute surprises:",
    int(df["large_absolute_surprise"].sum())
)
print(
    "Rows requiring numerical review:",
    int(df["feature_needs_review"].sum())
)

print("\n=== SURPRISE STATISTICS ===")
print(df["eps_surprise_absolute"].describe())

print("\n=== SURPRISE SIGN ===")
print(
    df["eps_surprise_sign"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\n=== CHRONOLOGICAL COVERAGE ===")
print(
    df.groupby("split").agg(
        samples=("symbol", "size"),
        companies=("symbol", "nunique"),
        first_event=("event_date", "min"),
        last_event=("event_date", "max")
    )
)

print("\n=== INFORMATION TIMING ===")
print(
    "Entries after event date:",
    int(df["entry_after_event_date"].sum())
)
print(
    "Timestamp-verified estimates:",
    int(df["estimate_timestamp_verified"].sum())
)
print(
    "Research-ready rows:",
    int(df["research_ready"].sum())
)

df.to_csv(
    OUT / "eps_features_PRELIMINARY.csv",
    index=False
)

df.loc[df["feature_needs_review"]].to_csv(
    OUT / "eps_numerical_review_queue.csv",
    index=False
)

print("\nStep 27 completed.")
print("No EPS estimates have been independently verified.")
print("Do not use these features for final evaluation yet.")
