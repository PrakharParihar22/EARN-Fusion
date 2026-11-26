
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step25")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    "outputs/step24/event_price_screen_PRELIMINARY.csv"
)

df["event_date"] = pd.to_datetime(
    df["event_date"], errors="coerce"
)

# Keep usable price-screen observations.
# This does NOT establish research readiness.
data = df.loc[
    df["price_status"] == "price_screen_passed"
].copy()

data = data.dropna(
    subset=["event_date", "reaction_return_screening"]
)

data["reaction_direction"] = (
    data["reaction_return_screening"] > 0
).astype(int)

# Enforce unique earnings-event identifiers
if data.duplicated(["symbol", "event_date"]).any():
    raise ValueError("Duplicate earnings events found")

# Split by unique chronological dates,
# avoiding shared dates across different splits.
dates = np.sort(data["event_date"].unique())

if len(dates) < 10:
    raise ValueError("Not enough unique dates for splitting")

train_end = dates[int(len(dates) * 0.70)]
val_end = dates[int(len(dates) * 0.85)]

data["split"] = np.select(
    [
        data["event_date"] < train_end,
        data["event_date"] < val_end
    ],
    ["train", "validation"],
    default="test"
)

# Explicit research limitations
data["point_in_time_verified"] = False
data["research_ready"] = False
data["label_type"] = "descriptive_event_reaction"
data["target_is_tradable_forecast"] = False

print("\n=== STEP 25: DATASET PREPARATION ===")
print("Total screened rows:", len(data))
print("Companies:", data["symbol"].nunique())

print("\n=== CHRONOLOGICAL SPLIT ===")
print(data["split"].value_counts())

print("\n=== DATE RANGES ===")
print(
    data.groupby("split")["event_date"]
    .agg(["min", "max"])
)

print("\n=== REACTION LABEL DISTRIBUTION ===")
print(
    pd.crosstab(
        data["split"],
        data["reaction_direction"]
    )
)

print("\n=== COMPANY COVERAGE ===")
print(
    pd.crosstab(data["symbol"], data["split"])
)

# Check for overlapping event dates across splits
date_sets = {
    split: set(group["event_date"])
    for split, group in data.groupby("split")
}

assert not (
    date_sets["train"] & date_sets["validation"]
)
assert not (
    date_sets["train"] & date_sets["test"]
)
assert not (
    date_sets["validation"] & date_sets["test"]
)

# Save datasets separately
for split in ["train", "validation", "test"]:
    subset = data[data["split"] == split]
    subset.to_csv(
        OUT / f"{split}_EXPLORATORY.csv",
        index=False
    )

data.to_csv(
    OUT / "earn_events_chronological_PRELIMINARY.csv",
    index=False
)

print("\nDataset split files saved.")
print("WARNING: Not approved for final model training.")
print("EPS timing, features and target must be validated.")
