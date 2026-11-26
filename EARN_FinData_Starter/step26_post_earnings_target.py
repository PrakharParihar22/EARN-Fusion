
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step26")
OUT.mkdir(parents=True, exist_ok=True)

events = pd.read_csv(
    "outputs/step25/earn_events_chronological_PRELIMINARY.csv"
)

prices = pd.read_csv(
    "outputs/step23/split_corrected_prices_PRELIMINARY.csv",
    low_memory=False
)

events["event_date"] = pd.to_datetime(
    events["event_date"], errors="coerce"
).dt.normalize()

prices["date"] = pd.to_datetime(
    prices["date"], errors="coerce"
).dt.normalize()

prices = prices.sort_values(
    ["symbol", "date"]
).reset_index(drop=True)

# Organized per-company trading calendars
stock_data = {
    symbol: group.reset_index(drop=True)
    for symbol, group in prices.groupby("symbol")
}

records = []

for _, event in events.iterrows():
    row = event.to_dict()

    symbol = row["symbol"]
    event_date = row["event_date"]

    row["entry_date"] = pd.NaT
    row["exit_date"] = pd.NaT
    row["post_event_return"] = np.nan
    row["post_event_direction"] = np.nan
    row["target_status"] = "requires_review"
    row["target_issue"] = ""
    row["research_ready"] = False

    stock = stock_data.get(symbol)

    if stock is None:
        row["target_issue"] = "Missing price history"
        records.append(row)
        continue

    matches = stock.index[
        stock["date"] == event_date
    ]

    if len(matches) != 1:
        row["target_issue"] = "Event date not unique"
        records.append(row)
        continue

    i = int(matches[0])

    # Entry: first trading close AFTER event date
    # Exit: next trading close after entry
    if i + 2 >= len(stock):
        row["target_issue"] = "Insufficient future prices"
        records.append(row)
        continue

    entry = stock.iloc[i + 1]
    exit_day = stock.iloc[i + 2]

    row["entry_date"] = entry["date"]
    row["exit_date"] = exit_day["date"]

    # Catch unusual trading-calendar gaps
    gap1 = (entry["date"] - event_date).days
    gap2 = (exit_day["date"] - entry["date"]).days

    if gap1 > 5 or gap2 > 5:
        row["target_issue"] = "Unusual trading gap"
        records.append(row)
        continue

    ret = exit_day["split_corrected_return"]

    if not np.isfinite(ret):
        row["target_issue"] = "Missing future return"
        records.append(row)
        continue

    row["post_event_return"] = float(ret)
    row["post_event_direction"] = int(ret > 0)

    # Screen extreme returns; do not erase them
    if abs(ret) > 0.30:
        row["target_issue"] = "Extreme future return"
        records.append(row)
        continue

    # Flag vendor disagreements, without assuming
    # the vendor-adjusted series is authoritative.
    difference = exit_day.get(
        "vendor_disagreement", np.nan
    )

    if pd.notna(difference) and difference > 0.05:
        row["target_issue"] = "Adjustment disagreement"
        records.append(row)
        continue

    row["target_status"] = "preliminary_target_available"
    row["target_issue"] = "No target-screen issue"
    records.append(row)

result = pd.DataFrame(records)

# Preserve Step 25 chronological assignments
# and flag targets crossing later split boundaries.
val_start = result.loc[
    result["split"] == "validation", "entry_date"
].min()

test_start = result.loc[
    result["split"] == "test", "entry_date"
].min()

crosses_train = (
    (result["split"] == "train")
    & (result["exit_date"] >= val_start)
)

crosses_val = (
    (result["split"] == "validation")
    & (result["exit_date"] >= test_start)
)

boundary = crosses_train | crosses_val

result.loc[boundary, "target_status"] = "requires_review"
result.loc[boundary, "target_issue"] = (
    "Target crosses split boundary"
)

print("\n=== STEP 26: POST-EARNINGS TARGET ===")

print("Input events:", len(events))

print("\n=== TARGET STATUS ===")
print(result["target_status"].value_counts())

print("\n=== TARGET ISSUES ===")
print(result["target_issue"].value_counts())

valid = result[
    result["target_status"]
    == "preliminary_target_available"
].copy()

print("\n=== PRELIMINARY TARGET COUNTS ===")
print(valid["split"].value_counts())

print("\n=== DIRECTION DISTRIBUTION ===")
print(pd.crosstab(
    valid["split"],
    valid["post_event_direction"]
))

print("\n=== ENTRY AND EXIT DATE RANGES ===")
print(
    valid.groupby("split")[
        ["entry_date", "exit_date"]
    ].agg(["min", "max"])
)

result["point_in_time_verified"] = False
result["research_ready"] = False
result["target_is_tradable_forecast"] = False

result.to_csv(
    OUT / "post_earnings_target_AUDIT.csv",
    index=False
)

valid.to_csv(
    OUT / "post_earnings_targets_PRELIMINARY.csv",
    index=False
)

print("\nStep 26 completed.")
print("No records approved for final model training.")
