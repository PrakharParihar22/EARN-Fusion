
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step06")
OUT.mkdir(parents=True, exist_ok=True)

earn = pd.read_csv(
    "outputs/step02/expanded_earnings_PRELIMINARY.csv",
    usecols=["symbol"]
)
symbols = set(earn["symbol"].dropna().str.upper())

parts = []

for chunk in pd.read_csv(
    "data/stock_prices_latest.csv",
    chunksize=250000,
    low_memory=False
):
    chunk.columns = chunk.columns.str.strip().str.lower()
    chunk["symbol"] = chunk["symbol"].str.upper()

    part = chunk[chunk.symbol.isin(symbols)].copy()
    if not part.empty:
        parts.append(part)

if not parts:
    raise ValueError("No selected stock prices found")

df = pd.concat(parts, ignore_index=True)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

for col in ["close", "close_adjusted", "split_coefficient"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values(["symbol", "date"]).copy()

if df.duplicated(["symbol", "date"]).any():
    raise ValueError("Duplicate company/date rows")

df["previous_close"] = df.groupby("symbol")["close"].shift(1)

df["previous_adjusted"] = (
    df.groupby("symbol")["close_adjusted"].shift(1)
)

# Raw close-to-close return
df["raw_return"] = (
    df["close"] / df["previous_close"] - 1
)

# Vendor adjusted close-to-close return
df["vendor_adjusted_return"] = (
    df["close_adjusted"] / df["previous_adjusted"] - 1
)

# Candidate split-corrected return.
# Assumes split_coefficient means new shares / old shares.
df["split_corrected_return"] = (
    df["close"] * df["split_coefficient"]
    / df["previous_close"] - 1
)

df["split_day"] = (
    df["split_coefficient"].notna()
    & ~np.isclose(df["split_coefficient"], 1.0)
)

# Flag disagreement rather than automatically deleting rows.
df["vendor_disagreement"] = (
    df["split_corrected_return"]
    - df["vendor_adjusted_return"]
).abs()

df["extreme_after_correction"] = (
    df["split_corrected_return"].abs() > 0.30
)

df["requires_review"] = (
    df["extreme_after_correction"]
    | (df["vendor_disagreement"] > 0.05)
    | (df["split_day"]
       & df["split_corrected_return"].abs().gt(0.30))
)

print("\n=== STEP 06: SPLIT RETURN VALIDATION ===")

print("Total price rows:", len(df))
print("Split days:", int(df["split_day"].sum()))

print("Raw extreme returns:",
      int(df["raw_return"].abs().gt(0.30).sum()))

print("Vendor adjusted extremes:",
      int(df["vendor_adjusted_return"].abs().gt(0.30).sum()))

print("Split-corrected extremes:",
      int(df["extreme_after_correction"].sum()))

print("\n=== KNOWN SPLIT EVENTS ===")

known = [
    ("AAPL", "2014-06-09"),
    ("AAPL", "2020-08-31"),
    ("NFLX", "2015-07-15"),
    ("TSLA", "2020-08-31"),
    ("NEE", "2020-10-27")
]

cols = [
    "symbol", "date", "split_coefficient",
    "raw_return", "vendor_adjusted_return",
    "split_corrected_return"
]

for symbol, date in known:
    row = df[
        (df["symbol"] == symbol)
        & (df["date"] == pd.Timestamp(date))
    ]
    print(row[cols].to_string(index=False))

print("\n=== ALL SPLIT DAYS ===")
print(
    df.loc[df["split_day"], cols]
    .to_string(index=False)
)

print("\n=== LARGE REMAINING RETURNS ===")
print(
    df.loc[df["extreme_after_correction"], cols]
    .assign(
        abs_return=lambda x: x[
            "split_corrected_return"
        ].abs()
    )
    .nlargest(20, "abs_return")
    .to_string(index=False)
)

df.to_csv(
    OUT / "split_corrected_prices_PRELIMINARY.csv",
    index=False
)

df.loc[df["requires_review"]].to_csv(
    OUT / "price_review_queue.csv",
    index=False
)

print("\nSaved Step 06 outputs.")
print("No original records were modified.")
print("Returns remain preliminary until verified.")
