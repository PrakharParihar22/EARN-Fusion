
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
NEWS = (
    ROOT.parent
    / "Financial-News-Semantic-Audit"
    / "data"
    / "processed"
    / "news_indices"
)

OUT = ROOT / "outputs" / "step17"
OUT.mkdir(parents=True, exist_ok=True)

MANIFEST = (
    ROOT / "outputs" / "step15"
    / "sequence_metadata.csv"
)

if not NEWS.is_dir():
    raise FileNotFoundError(
        f"News folder not found: {NEWS}\n"
        "Update NEWS to your actual news_indices path."
    )

events = pd.read_csv(MANIFEST)
events["entry_date"] = pd.to_datetime(
    events["entry_date"]
).dt.normalize()

events["symbol"] = events["symbol"].str.upper()

news_parts = []

for file in sorted(NEWS.glob("*_news_index.csv")):
    df = pd.read_csv(file)

    if not {"date", "representative_headline"}.issubset(
        df.columns
    ):
        print("Skipped file:", file.name)
        continue

    symbol = file.name.split("_")[0].upper()

    df["symbol"] = symbol
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    ).dt.normalize()

    df["representative_headline"] = (
        df["representative_headline"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df = df[
        df["date"].notna()
        & df["representative_headline"].ne("")
    ].copy()

    news_parts.append(df[
        ["symbol", "date", "representative_headline"]
    ])

if not news_parts:
    raise ValueError("No usable news index records found")

news = pd.concat(news_parts, ignore_index=True)

news = news.drop_duplicates(
    ["symbol", "date", "representative_headline"]
)

print("\n=== STEP 34B: NEWS COVERAGE AUDIT ===")
print("Market observations:", len(events))
print("Available news headlines:", len(news))
print("News symbols:", news["symbol"].nunique())

print("\n=== NEWS DATE RANGES BY COMPANY ===")

ranges = news.groupby("symbol").agg(
    headlines=("date", "size"),
    first_date=("date", "min"),
    last_date=("date", "max")
)

print(ranges.to_string())

print("\n=== STOCK OVERLAP ===")
stock_symbols = set(events["symbol"])
news_symbols = set(news["symbol"])

print("Overlapping symbols:",
      sorted(stock_symbols & news_symbols))
print("Stocks with no news index:",
      len(stock_symbols - news_symbols))

# Date-only headlines must precede the entry date.
# Do not use same-day news without timestamps.
# Count availability within trailing calendar windows.

news_lookup = {
    symbol: group["date"].to_numpy(
        dtype="datetime64[ns]"
    )
    for symbol, group in news.groupby("symbol")
}

records = []

for _, event in events.iterrows():
    row = event.to_dict()
    dates = news_lookup.get(
        row["symbol"],
        np.array([], dtype="datetime64[ns]")
    )

    cutoff = np.datetime64(
        row["entry_date"].to_datetime64()
    )

    for days in [1, 3, 7, 30]:
        lower = cutoff - np.timedelta64(days, "D")

        # Strictly earlier dates only
        count = int(
            ((dates >= lower) & (dates < cutoff)).sum()
        )

        row[f"news_rows_prior_{days}d"] = count
        row[f"has_news_prior_{days}d"] = count > 0

    records.append(row)

result = pd.DataFrame(records)

print("\n=== COVERAGE BY SPLIT ===")

for split, group in result.groupby("split"):
    print(f"\n{split.upper()} | n={len(group)}")

    for days in [1, 3, 7, 30]:
        n = int(group[f"has_news_prior_{days}d"].sum())
        pct = n / len(group) * 100

        print(
            f"  Prior {days:2d} calendar days:"
            f" {n:4d} events ({pct:.1f}%)"
        )

print("\n=== TOTAL COVERAGE ===")
for days in [1, 3, 7, 30]:
    print(
        f"Prior {days}d:",
        int(result[f"has_news_prior_{days}d"].sum())
    )

# Check obvious headline reuse across companies.
reused = (
    news.groupby("representative_headline")
    ["symbol"].nunique()
)

print("\nHeadlines appearing across multiple companies:",
      int((reused > 1).sum()))

ranges.to_csv(
    OUT / "news_date_ranges.csv"
)

result.to_csv(
    OUT / "event_news_coverage.csv",
    index=False
)

print("\nFiles saved:", OUT.resolve())
print("Audit only: No news features joined to model.")
