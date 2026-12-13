
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step04")
OUT.mkdir(parents=True, exist_ok=True)

earnings = pd.read_csv(
    "outputs/step02/expanded_earnings_PRELIMINARY.csv"
)

earnings["event_date"] = pd.to_datetime(
    earnings["event_date"], errors="coerce"
)

symbols = set(earnings["symbol"].unique())

# Read price dataset in chunks
parts = []

for chunk in pd.read_csv(
    "data/stock_prices_latest.csv",
    chunksize=250000,
    low_memory=False
):
    chunk.columns = chunk.columns.str.lower().str.strip()
    selected = chunk[chunk["symbol"].isin(symbols)].copy()

    if not selected.empty:
        parts.append(selected)

prices = pd.concat(parts, ignore_index=True)

print("\n=== PRICE COLUMNS ===")
print(prices.columns.tolist())

prices["date"] = pd.to_datetime(
    prices["date"], errors="coerce"
)

prices["close"] = pd.to_numeric(
    prices["close"], errors="coerce"
)

prices = prices.dropna(subset=["date", "close"])
prices = prices.sort_values(["symbol", "date"])

# Calculate consecutive closing-price movements
prices["previous_close"] = (
    prices.groupby("symbol")["close"].shift(1)
)

prices["daily_return"] = (
    prices["close"] / prices["previous_close"] - 1
)

# Flag extreme changes for review, not deletion
prices["extreme_price_change"] = (
    prices["daily_return"].abs() > 0.30
)

print("\n=== EXTREME DAILY PRICE CHANGES ===")

extreme = prices[prices["extreme_price_change"]].copy()

print("Events above 30%:", len(extreme))

print(
    extreme[
        ["symbol", "date", "previous_close",
         "close", "daily_return"]
    ].sort_values(
        "daily_return",
        key=lambda x: x.abs(),
        ascending=False
    ).head(30).to_string(index=False)
)

# Inspect unmatched earnings events
available = prices[["symbol", "date"]].drop_duplicates()

matched = earnings.merge(
    available,
    left_on=["symbol", "event_date"],
    right_on=["symbol", "date"],
    how="left",
    indicator=True
)

unmatched = matched[
    matched["_merge"] == "left_only"
].copy()

print("\n=== UNMATCHED EARNINGS EVENTS ===")
print(
    unmatched[["symbol", "event_date"]]
    .to_string(index=False)
)

# Save the audit outputs
extreme.to_csv(
    OUT / "extreme_price_changes.csv",
    index=False
)

unmatched.to_csv(
    OUT / "unmatched_earnings.csv",
    index=False
)

print("\n=== FINAL AUDIT SUMMARY ===")
print("Companies:", prices["symbol"].nunique())
print("Price records:", len(prices))
print("Extreme price movements:", len(extreme))
print("Unmatched earnings:", len(unmatched))

print("\nAudit completed.")
print("No observations have been deleted.")
print("Corporate actions are not yet independently verified.")
