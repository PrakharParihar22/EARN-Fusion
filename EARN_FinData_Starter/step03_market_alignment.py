
import pandas as pd
from pathlib import Path

DATA = Path("data")
OUT = Path("outputs/step03")
OUT.mkdir(parents=True, exist_ok=True)

# Load selected earnings events
earnings = pd.read_csv(
    "outputs/step02/expanded_earnings_PRELIMINARY.csv"
)

earnings.columns = earnings.columns.str.strip().str.lower()
earnings["symbol"] = earnings["symbol"].str.upper()
earnings["event_date"] = pd.to_datetime(
    earnings["event_date"], errors="coerce"
).dt.normalize()

print("=== STEP 03: MARKET ALIGNMENT ===")
print("Earnings events:", len(earnings))
print("Companies:", earnings["symbol"].nunique())

# Read large stock price data in chunks
price_parts = []

for chunk in pd.read_csv(
    DATA / "stock_prices_latest.csv",
    chunksize=250000,
    low_memory=False
):
    chunk.columns = chunk.columns.str.strip().str.lower()

    selected = chunk[
        chunk["symbol"].isin(earnings["symbol"].unique())
    ].copy()

    if not selected.empty:
        price_parts.append(selected)

if not price_parts:
    raise ValueError("No matching stock prices found.")

prices = pd.concat(price_parts, ignore_index=True)

prices["date"] = pd.to_datetime(
    prices["date"], errors="coerce"
).dt.normalize()

prices = prices.dropna(subset=["date"])

# Check ambiguous symbol/date price records
duplicates = prices.duplicated(
    ["symbol", "date"], keep=False
)

print("Duplicate price rows:", duplicates.sum())

prices = prices[~duplicates].copy()

print("Selected price records:", len(prices))

# Check whether earnings dates are trading dates
price_dates = prices[
    ["symbol", "date"]
].drop_duplicates()

merged = earnings.merge(
    price_dates,
    left_on=["symbol", "event_date"],
    right_on=["symbol", "date"],
    how="left",
    indicator=True,
    validate="many_to_one"
)

merged["exact_price_match"] = (
    merged["_merge"] == "both"
)

print("\n=== ALIGNMENT SUMMARY ===")
print("Total earnings:", len(merged))
print(
    "Exact date matches:",
    int(merged["exact_price_match"].sum())
)
print(
    "Unmatched dates:",
    int((~merged["exact_price_match"]).sum())
)

print("\n=== COMPANY-WISE COVERAGE ===")
coverage = merged.groupby("symbol").agg(
    total_events=("symbol", "size"),
    exact_matches=("exact_price_match", "sum")
)

coverage["coverage_pct"] = (
    coverage["exact_matches"]
    / coverage["total_events"] * 100
).round(2)

print(coverage.to_string())

# Save audit outputs
merged.to_csv(
    OUT / "market_alignment_PRELIMINARY.csv",
    index=False
)

coverage.to_csv(
    OUT / "company_market_coverage.csv"
)

print("\n=== STATUS ===")
print("Market coverage audit completed.")
print("No research-ready status has been assigned.")
print("No final reaction labels have been generated.")
