
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

events = pd.read_csv(
    OUT / "earn_events_with_release_times_PRELIMINARY.csv"
)
prices = pd.read_csv("data/stock_prices_latest.csv")

# Normalize column names
prices.columns = prices.columns.str.lower().str.strip()
events["event_date"] = pd.to_datetime(events["event_date"])
events["release_time"] = events["release_time"].str.lower()

# Identify price columns
date_col = "date" if "date" in prices.columns else "price_date"

adjusted_candidates = [
    "adjusted_close", "adj_close", "adjclose"
]
price_col = next(
    (c for c in adjusted_candidates if c in prices.columns),
    None
)

if price_col is None:
    if "close" not in prices.columns:
        raise ValueError("No recognized closing-price column")
    price_col = "close"
    print("WARNING: Using unadjusted close; corporate actions must be checked.")

print("Selected price column:", price_col)

prices["price_date"] = pd.to_datetime(prices[date_col])
prices["symbol"] = prices["symbol"].astype(str).str.upper()
prices[price_col] = pd.to_numeric(
    prices[price_col], errors="coerce"
)

prices = prices[
    prices["symbol"].isin(events["symbol"].unique())
].copy()

prices = prices.dropna(subset=["price_date", price_col])
prices = prices.sort_values(["symbol", "price_date"])

if prices.duplicated(["symbol", "price_date"]).any():
    raise ValueError("Duplicate stock-price dates detected.")

# Obtain adjacent trading closes
prices["previous_close"] = (
    prices.groupby("symbol")[price_col].shift(1)
)
prices["next_close"] = (
    prices.groupby("symbol")[price_col].shift(-1)
)
prices["next_date"] = (
    prices.groupby("symbol")["price_date"].shift(-1)
)

prices = prices.rename(
    columns={price_col: "event_close"}
)

# Match only an exact trading session to the event date
merged = events.merge(
    prices[
        [
            "symbol", "price_date", "event_close",
            "previous_close", "next_close", "next_date"
        ]
    ],
    left_on=["symbol", "event_date"],
    right_on=["symbol", "price_date"],
    how="left",
    validate="one_to_one"
)

# Diagnostic reaction, not a tradable forecast
post = merged["release_time"].eq("post")
pre = merged["release_time"].eq("pre")

merged["reaction_return"] = np.nan

merged.loc[post, "reaction_return"] = (
    merged.loc[post, "next_close"]
    / merged.loc[post, "event_close"] - 1
)

merged.loc[pre, "reaction_return"] = (
    merged.loc[pre, "event_close"]
    / merged.loc[pre, "previous_close"] - 1
)

merged["reaction_direction"] = np.where(
    merged["reaction_return"].notna(),
    (merged["reaction_return"] > 0).astype(int),
    np.nan
)

merged["timing_label_available"] = (
    merged["reaction_return"].notna()
)

# Preserve the preliminary status
merged["research_ready"] = False

merged.to_csv(
    OUT / "earnings_timing_aware_PRELIMINARY.csv",
    index=False
)

print("\n=== REACTION LABEL VALIDATION ===")
print("Total events:", len(merged))
print("Valid reaction labels:",
      merged["timing_label_available"].sum())
print("Missing reaction labels:",
      merged["reaction_return"].isna().sum())

print("\n=== BY COMPANY ===")
print(
    merged.groupby("symbol")["timing_label_available"]
    .agg(["sum", "count"])
)

print("\n=== REACTION STATISTICS ===")
print(merged["reaction_return"].describe())

print("\n=== REACTION DIRECTION ===")
print(merged["reaction_direction"].value_counts(dropna=False))

print("\nSaved preliminary timing-aware dataset.")
