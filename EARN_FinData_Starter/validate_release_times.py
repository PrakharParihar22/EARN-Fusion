
import pandas as pd

# Load original earnings data
earnings = pd.read_csv("data/earnings_latest.csv")

# Load our prepared event dataset
events = pd.read_csv(
    "outputs/earn_events_PRELIMINARY_NOT_FOR_FINAL_TRAINING.csv"
)

# Select the relevant source columns
earnings = earnings[
    ["symbol", "date", "release_time"]
].copy()

earnings["date"] = pd.to_datetime(earnings["date"]).dt.normalize()
events["event_date"] = pd.to_datetime(
    events["event_date"]
).dt.normalize()

# Check for ambiguous source event keys
duplicates = earnings.duplicated(
    ["symbol", "date"], keep=False
)

print("Duplicate source rows:", duplicates.sum())

# Preserve duplicate keys for review rather than guessing
ambiguous = earnings[duplicates].copy()
ambiguous.to_csv(
    "outputs/ambiguous_release_times.csv", index=False
)

unique_earnings = earnings[~duplicates]

# Merge release timing with the 140 events
merged = events.merge(
    unique_earnings,
    left_on=["symbol", "event_date"],
    right_on=["symbol", "date"],
    how="left",
    validate="one_to_one",
    indicator=True
)

merged["release_time"] = (
    merged["release_time"]
    .fillna("unknown")
    .str.lower()
)

print("\n=== MATCH STATUS ===")
print(merged["_merge"].value_counts())

print("\n=== RELEASE TIMING ===")
print(merged["release_time"].value_counts())

print("\n=== COMPANY-WISE TIMING ===")
print(pd.crosstab(
    merged["symbol"],
    merged["release_time"]
))

print("\n=== KNOWN TIMING EVENTS ===")
print(merged["release_time"].isin(["pre", "post"]).sum())

# These records are not yet point-in-time verified
merged.to_csv(
    "outputs/earn_events_with_release_times_PRELIMINARY.csv",
    index=False
)

print("\nRelease timing audit completed.")
