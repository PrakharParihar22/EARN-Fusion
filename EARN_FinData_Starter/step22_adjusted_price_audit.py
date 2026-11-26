
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step22")
OUT.mkdir(parents=True, exist_ok=True)

earnings = pd.read_csv(
    "outputs/step19/expanded_earnings_PRELIMINARY.csv"
)
earnings["event_date"] = pd.to_datetime(
    earnings["event_date"], errors="coerce"
).dt.normalize()

symbols = set(earnings["symbol"].str.upper())

# Read only selected companies to reduce memory use
parts = []

for chunk in pd.read_csv(
    "data/stock_prices_latest.csv",
    chunksize=250000,
    low_memory=False
):
    chunk.columns = chunk.columns.str.strip().str.lower()
    chunk["symbol"] = chunk["symbol"].str.upper()
    selected = chunk[chunk["symbol"].isin(symbols)].copy()

    if not selected.empty:
        parts.append(selected)

prices = pd.concat(parts, ignore_index=True)

required = [
    "symbol", "date", "close",
    "close_adjusted", "split_coefficient"
]

missing = set(required) - set(prices.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

prices["date"] = pd.to_datetime(
    prices["date"], errors="coerce"
).dt.normalize()

for col in ["close", "close_adjusted", "split_coefficient"]:
    prices[col] = pd.to_numeric(
        prices[col], errors="coerce"
    )

prices = prices.sort_values(["symbol", "date"])

if prices.duplicated(["symbol", "date"]).any():
    raise ValueError("Duplicate price dates found")

# Raw and adjusted daily returns
prices["raw_return"] = (
    prices.groupby("symbol")["close"].pct_change(
        fill_method=None
    )
)

prices["adjusted_return"] = (
    prices.groupby("symbol")["close_adjusted"].pct_change(
        fill_method=None
    )
)

# Suspicious changes in raw prices
prices["raw_extreme"] = (
    prices["raw_return"].abs() > 0.30
)

# Suspicious changes after price adjustment
prices["adjusted_extreme"] = (
    prices["adjusted_return"].abs() > 0.30
)

# Coefficient different from 1 usually signals
# corporate action, subject to source convention
prices["split_flag"] = (
    prices["split_coefficient"].notna()
    & ~np.isclose(prices["split_coefficient"], 1.0)
)

# Check disagreement between raw and adjusted returns
prices["adjustment_difference"] = (
    prices["raw_return"] - prices["adjusted_return"]
).abs()

print("\n=== RAW VS ADJUSTED PRICE AUDIT ===")
print("Price rows:", len(prices))
print("Raw extreme moves:", int(prices["raw_extreme"].sum()))
print(
    "Adjusted extreme moves:",
    int(prices["adjusted_extreme"].sum())
)
print("Split indicators:", int(prices["split_flag"].sum()))

print("\n=== RAW EXTREMES AFTER ADJUSTMENT ===")
cols = [
    "symbol", "date", "close", "close_adjusted",
    "split_coefficient", "raw_return", "adjusted_return"
]

print(
    prices.loc[prices["raw_extreme"], cols]
    .sort_values(
        "raw_return", key=lambda x: x.abs(),
        ascending=False
    )
    .head(30).to_string(index=False)
)

print("\n=== REMAINING ADJUSTED EXTREMES ===")
print(
    prices.loc[prices["adjusted_extreme"], cols]
    .sort_values(
        "adjusted_return", key=lambda x: x.abs(),
        ascending=False
    )
    .head(30).to_string(index=False)
)

# Inspect exact-date unmatched events
unmatched = pd.read_csv(
    "outputs/step21/unmatched_earnings.csv"
)
unmatched["event_date"] = pd.to_datetime(
    unmatched["event_date"]
).dt.normalize()

print("\n=== UNMATCHED EVENT DIAGNOSTICS ===")
for _, event in unmatched.iterrows():
    symbol = event["symbol"]
    date = event["event_date"]

    stock = prices[prices["symbol"] == symbol]
    before = stock.loc[
        stock["date"] < date, "date"
    ].max()
    after = stock.loc[
        stock["date"] > date, "date"
    ].min()

    print(
        symbol, date.date(),
        "| preceding:", before,
        "| following:", after
    )

print("\n=== COMPANY PRICE COVERAGE ===")
coverage = prices.groupby("symbol").agg(
    first_date=("date", "min"),
    last_date=("date", "max"),
    price_rows=("date", "size"),
    adjusted_extremes=("adjusted_extreme", "sum")
)
print(coverage.loc[
    coverage.index.intersection(["GS", "ICAD", "CRNT"])
].to_string())

# Save audit files
prices.loc[
    prices["raw_extreme"] | prices["adjusted_extreme"],
    cols + ["adjustment_difference"]
].to_csv(OUT / "price_anomalies.csv", index=False)

prices.loc[
    prices["split_flag"], cols
].to_csv(OUT / "split_indicators.csv", index=False)

coverage.to_csv(OUT / "company_price_coverage.csv")

print("\nStep 22 audit completed.")
print("No rows removed or verification flags changed.")
