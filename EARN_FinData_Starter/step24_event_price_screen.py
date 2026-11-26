
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step24")
OUT.mkdir(parents=True, exist_ok=True)

earn = pd.read_csv(
    "outputs/step19/expanded_earnings_PRELIMINARY.csv"
)

prices = pd.read_csv(
    "outputs/step23/split_corrected_prices_PRELIMINARY.csv",
    low_memory=False
)

earn["event_date"] = pd.to_datetime(
    earn["event_date"], errors="coerce"
).dt.normalize()

prices["date"] = pd.to_datetime(
    prices["date"], errors="coerce"
).dt.normalize()

# Check all required fields before screening
required = [
    "symbol", "date", "split_corrected_return",
    "previous_close", "close", "split_coefficient"
]

missing = set(required) - set(prices.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

prices = prices.sort_values(["symbol", "date"])

# Each event receives a quality status and diagnostics.
records = []

for _, event in earn.iterrows():
    symbol = event["symbol"]
    date = event["event_date"]

    stock = prices[prices["symbol"] == symbol]

    # Require the actual event date to be present.
    current = stock[stock["date"] == date]

    record = event.to_dict()
    record["price_status"] = "missing_market_coverage"
    record["price_issue"] = ""
    record["reaction_return_screening"] = np.nan
    record["research_ready"] = False

    if current.empty:
        record["price_issue"] = "No release-day price"
        records.append(record)
        continue

    loc = stock.index.get_loc(current.index[0])

    # Build a local date-ordered view
    stock = stock.reset_index(drop=True)
    idx = stock.index[stock["date"] == date][0]

    release = str(
        event.get("release_time", "unknown")
    ).lower()

    # Pre-market: prior close to release-day close.
    # Post-market: release-day close to next close.
    # These are descriptive reaction windows only.
    if release == "pre":
        needed = [idx]
    elif release == "post":
        needed = [idx + 1]
    else:
        record["price_issue"] = "Unknown release timing"
        records.append(record)
        continue

    if any(i < 0 or i >= len(stock) for i in needed):
        record["price_issue"] = "Insufficient price window"
        records.append(record)
        continue

    window = stock.iloc[needed]

    if window["split_corrected_return"].isna().any():
        record["price_issue"] = "Missing return"
    elif (
        window["split_corrected_return"].abs() > 0.30
    ).any():
        record["price_issue"] = "Extreme corrected return"
        record["price_status"] = "price_review_required"
    else:
        record["price_status"] = "price_screen_passed"
        record["price_issue"] = "No extreme return flagged"

    record["reaction_return_screening"] = (
        window["split_corrected_return"].iloc[0]
    )

    record["research_ready"] = False
    records.append(record)

result = pd.DataFrame(records)

print("\n=== STEP 24: EVENT PRICE SCREEN ===")
print("Total earnings events:", len(result))

print("\n=== PRICE QUALITY STATUS ===")
print(result["price_status"].value_counts())

print("\n=== ISSUES ===")
print(result["price_issue"].value_counts())

print("\n=== COMPANY-WISE SCREEN ===")
print(pd.crosstab(
    result["symbol"],
    result["price_status"]
).to_string())

result.to_csv(
    OUT / "event_price_screen_PRELIMINARY.csv",
    index=False
)

print("\nSaved screening results.")
print("No events marked research-ready.")
