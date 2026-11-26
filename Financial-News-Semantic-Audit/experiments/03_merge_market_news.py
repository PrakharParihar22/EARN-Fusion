from pathlib import Path
import pandas as pd
import numpy as np
import sys

# ---------------------------------------------------------
# Usage
# ---------------------------------------------------------

if len(sys.argv) < 2:
    print('Usage:')
    print('python experiments/03_merge_market_news.py "PATH_TO_AAPL_FOLDER"')
    sys.exit()

raw_dir = Path(sys.argv[1])

stock_files = list(raw_dir.glob("stocks_ts_*.csv"))

if not stock_files:
    raise FileNotFoundError("Stock CSV not found.")

stock_path = stock_files[0]

news_path = Path("data/processed/aapl_news_index.csv")

if not news_path.exists():
    raise FileNotFoundError(
        "data/processed/aapl_news_index.csv not found."
    )

# ---------------------------------------------------------
# 1. Load datasets
# ---------------------------------------------------------

stock = pd.read_csv(stock_path)
news = pd.read_csv(news_path)

print("\n================================")
print("LOADING DATA")
print("================================")

print("Stock shape:", stock.shape)
print("News shape :", news.shape)

# ---------------------------------------------------------
# 2. Parse dates
# ---------------------------------------------------------

stock["date"] = pd.to_datetime(
    stock["date"],
    errors="coerce"
)

news["date"] = pd.to_datetime(
    news["date"],
    errors="coerce"
)

# ---------------------------------------------------------
# 3. Sort chronologically
# ---------------------------------------------------------

stock = stock.sort_values("date").reset_index(drop=True)
news = news.sort_values("date").reset_index(drop=True)

print("\nStock range:")
print(stock["date"].min(), "to", stock["date"].max())

print("\nNews range:")
print(news["date"].min(), "to", news["date"].max())

# ---------------------------------------------------------
# 4. Check news dates against market dates
# ---------------------------------------------------------

stock_dates = set(stock["date"])
news_dates = set(news["date"])

exact_matches = news_dates.intersection(stock_dates)
unmatched_news_dates = news_dates.difference(stock_dates)

print("\n================================")
print("DATE ALIGNMENT")
print("================================")

print("Unique news dates :", len(news_dates))
print("Exact market matches:", len(exact_matches))
print("Unmatched news dates:", len(unmatched_news_dates))

if unmatched_news_dates:
    print("\nUnmatched dates:")
    for date in sorted(unmatched_news_dates):
        print(date.date())

# ---------------------------------------------------------
# 5. Exact-date merge
# ---------------------------------------------------------

merged = pd.merge(
    stock,
    news,
    on="date",
    how="inner"
)

merged = merged.sort_values("date").reset_index(drop=True)

print("\n================================")
print("MERGED DATA")
print("================================")

print("Merged shape:")
print(merged.shape)

print("\nDate range:")
print(
    merged["date"].min(),
    "to",
    merged["date"].max()
)

# ---------------------------------------------------------
# 6. Author-style target
# ---------------------------------------------------------
# This follows the public Chen et al. code:
#
# Diff = close - PrevDayClose
#
# Diff > 0 -> 1
# otherwise -> 0

merged["author_diff"] = (
    merged["close"] -
    merged["PrevDayClose"]
)

merged["author_target"] = (
    merged["author_diff"] > 0
).astype(int)

# ---------------------------------------------------------
# 7. Next-day target
# ---------------------------------------------------------

merged["nextday_target"] = (
    merged["NextDayTrend"]
    .astype(int)
)

# ---------------------------------------------------------
# 8. Compare targets
# ---------------------------------------------------------

print("\n================================")
print("TARGET DISTRIBUTIONS")
print("================================")

print("\nAuthor-style target:")
print(
    merged["author_target"]
    .value_counts()
    .sort_index()
)

print("\nNext-day target:")
print(
    merged["nextday_target"]
    .value_counts()
    .sort_index()
)

target_agreement = (
    merged["author_target"]
    ==
    merged["nextday_target"]
).mean()

print("\nAuthor target vs NextDayTrend agreement:")
print(
    round(target_agreement * 100, 2),
    "%"
)

# ---------------------------------------------------------
# 9. Check missing values on merged period
# ---------------------------------------------------------

important_columns = [
    "open",
    "high",
    "low",
    "close",
    "adjclose",
    "volume",
    "rsi",
    "12-Day EMA",
    "26-Day EMA",
    "MACD",
    "SAR",
    "Upper Band",
    "Middle Band",
    "Lower Band",
    "Slow k",
    "Slow d",
    "representative_headline",
    "author_target",
    "nextday_target"
]

print("\n================================")
print("MISSING VALUES")
print("================================")

print(
    merged[important_columns]
    .isnull()
    .sum()
)

# ---------------------------------------------------------
# 10. Define safe market features
# ---------------------------------------------------------

market_features = [
    "open",
    "high",
    "low",
    "close",
    "adjclose",
    "volume",

    "rsi",
    "12-Day EMA",
    "26-Day EMA",
    "MACD",
    "SAR",

    "Upper Band",
    "Middle Band",
    "Lower Band",

    "Slow k",
    "Slow d"
]

print("\nMarket features:")
for feature in market_features:
    print(" -", feature)

# ---------------------------------------------------------
# 11. Create author-faithful modelling dataset
# ---------------------------------------------------------

author_columns = (
    ["date", "symbol"]
    + market_features
    + [
        "PrevDayClose",
        "representative_headline",
        "positive_score",
        "neutral_score",
        "negative_score",
        "author_target"
    ]
)

author_df = merged[
    [c for c in author_columns if c in merged.columns]
].copy()

# ---------------------------------------------------------
# 12. Create clean next-day modelling dataset
# ---------------------------------------------------------

research_columns = (
    ["date", "symbol"]
    + market_features
    + [
        "representative_headline",
        "positive_score",
        "neutral_score",
        "negative_score",
        "nextday_target"
    ]
)

research_df = merged[
    [c for c in research_columns if c in merged.columns]
].copy()

# ---------------------------------------------------------
# 13. Remove rows with required missing values
# ---------------------------------------------------------

author_before = len(author_df)

author_df = author_df.dropna(
    subset=[
        "representative_headline",
        "author_target"
    ]
)

research_before = len(research_df)

research_df = research_df.dropna(
    subset=[
        "representative_headline",
        "nextday_target"
    ]
)

print("\n================================")
print("FINAL DATASETS")
print("================================")

print(
    "Author-style:",
    author_before,
    "->",
    len(author_df)
)

print(
    "Next-day research:",
    research_before,
    "->",
    len(research_df)
)

# ---------------------------------------------------------
# 14. Save
# ---------------------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(
    parents=True,
    exist_ok=True
)

author_output = (
    output_dir /
    "aapl_author_baseline.csv"
)

research_output = (
    output_dir /
    "aapl_nextday_research.csv"
)

author_df.to_csv(
    author_output,
    index=False
)

research_df.to_csv(
    research_output,
    index=False
)

print("\nSaved:")
print(author_output)
print(research_output)

# ---------------------------------------------------------
# 15. Preview
# ---------------------------------------------------------

print("\n================================")
print("RESEARCH DATA PREVIEW")
print("================================")

print(
    research_df[
        [
            "date",
            "close",
            "representative_headline",
            "nextday_target"
        ]
    ].head(10)
)

print("\nMERGE COMPLETE")