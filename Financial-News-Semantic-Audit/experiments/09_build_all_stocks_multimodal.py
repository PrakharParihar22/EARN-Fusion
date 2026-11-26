from pathlib import Path
import pandas as pd
import numpy as np
import re

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

STOCKS = [
    "AAPL", "AMT", "ATVI", "BIO",
    "JNJ", "NDAQ", "NFLX", "NVDA",
    "PLD", "SBUX", "SCHW", "TSLA"
]

MARKET_FEATURES = [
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


def iter_number(path):
    match = re.search(r"headlinesIter(\d+)", path.name)
    return int(match.group(1)) if match else 999999


def build_news_index(stock_dir, symbol):

    # Search recursively because some ZIPs may create nested folders
    polarity_candidates = list(
        stock_dir.rglob("textPolarity.csv")
    )

    if not polarity_candidates:
        print(
            f"WARNING: {symbol}: textPolarity.csv not found"
        )
        return pd.DataFrame()

    polarity_path = polarity_candidates[0]

    # All headlines belonging to this stock should be
    # relative to the folder containing textPolarity.csv
    actual_data_dir = polarity_path.parent
    print(
        f"{symbol} data folder:",
        actual_data_dir
    )

    polarity_df = pd.read_csv(polarity_path)

    polarity_df = polarity_df.rename(
        columns={"Unnamed: 0": "date"}
    )

    polarity_df["date"] = pd.to_datetime(
        polarity_df["date"],
        errors="coerce"
    )

    headline_records = []

    for i in range(len(polarity_df)):

        file_path = actual_data_dir / f"headlinesIter{i}.csv"

        if not file_path.exists():
            continue

        try:
            df = pd.read_csv(file_path)
        except Exception:
            continue

        if len(df) == 0:
            continue

        required = [
            "Titles",
            "Positive",
            "Neutral",
            "Negative"
        ]

        if not all(
            col in df.columns
            for col in required
        ):
            continue

        temp = df.copy()

        temp["date"] = (
            polarity_df.iloc[i]["date"]
        )

        temp["iteration"] = i

        headline_records.append(temp)

    if not headline_records:
        return pd.DataFrame()

    headlines = pd.concat(
        headline_records,
        ignore_index=True
    )

    headlines["Titles"] = (
        headlines["Titles"]
        .astype(str)
        .str.strip()
    )

    # Remove duplicate headline/date combinations
    headlines = headlines.drop_duplicates(
        subset=["date", "Titles"]
    )

    selected_records = []

    for date, group in headlines.groupby("date"):

        positive_sum = group["Positive"].sum()
        negative_sum = group["Negative"].sum()

        if positive_sum >= negative_sum:

            direction = "Positive"

            selected_idx = (
                group["Positive"].idxmax()
            )

        else:

            direction = "Negative"

            selected_idx = (
                group["Negative"].idxmax()
            )

        selected = group.loc[selected_idx]

        selected_records.append({

            "date": date,

            "headline_count":
                len(group),

            "positive_sum":
                positive_sum,

            "negative_sum":
                negative_sum,

            "selected_direction":
                direction,

            "representative_headline":
                selected["Titles"],

            "representative_polarity":
                selected.get(
                    "Polarity",
                    np.nan
                ),

            "positive_score":
                selected["Positive"],

            "neutral_score":
                selected["Neutral"],

            "negative_score":
                selected["Negative"]
        })

    news_index = pd.DataFrame(
        selected_records
    )

    news_index = news_index.sort_values(
        "date"
    ).reset_index(drop=True)

    news_index["symbol"] = symbol

    return news_index


def process_stock(symbol):

    print("\n================================")
    print(symbol)
    print("================================")

    stock_dir = RAW_DIR / symbol

    if not stock_dir.exists():

        print("Folder missing.")
        return None, None

    # -----------------------------------------
    # NEWS
    # -----------------------------------------

    news = build_news_index(
        stock_dir,
        symbol
    )

    if len(news) == 0:

        print("No usable news.")
        return None, None

    print(
        "Usable news dates:",
        len(news)
    )

    # Save individual news index

    news_dir = (
        PROCESSED_DIR /
        "news_indices"
    )

    news_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    news.to_csv(
        news_dir /
        f"{symbol.lower()}_news_index.csv",
        index=False
    )

    # -----------------------------------------
    # MARKET DATA
    # -----------------------------------------

    stock_files = list(
        stock_dir.rglob(
            "stocks_ts_*.csv"
        )
    )

    if not stock_files:

        print(
            "Stock market CSV missing."
        )

        return None, None

    market = pd.read_csv(
        stock_files[0]
    )

    market["date"] = pd.to_datetime(
        market["date"],
        errors="coerce"
    )

    market = market.sort_values(
        "date"
    ).reset_index(drop=True)

    print(
        "Market rows:",
        len(market)
    )

    # -----------------------------------------
    # EXACT DATE MERGE
    # -----------------------------------------

    merged = market.merge(
        news,
        on="date",
        how="inner",
        suffixes=(
            "_market",
            "_news"
        )
    )

    print(
        "Merged news/market rows:",
        len(merged)
    )

    # -----------------------------------------
    # TARGET
    # -----------------------------------------

    merged["nextday_target"] = (
        merged["NextDayTrend"]
        .astype(int)
    )

    # -----------------------------------------
    # REMOVE FUTURE INFORMATION
    # -----------------------------------------

    safe_columns = (
        ["date"]
        + MARKET_FEATURES
        + [
            "representative_headline",
            "positive_score",
            "neutral_score",
            "negative_score",
            "selected_direction",
            "headline_count",
            "nextday_target"
        ]
    )

    clean = merged[
        safe_columns
    ].copy()

    clean["symbol"] = symbol

    # Move symbol near front
    columns = (
        ["symbol", "date"]
        +
        [
            col
            for col in clean.columns
            if col not in [
                "symbol",
                "date"
            ]
        ]
    )

    clean = clean[columns]

    # Drop missing model inputs
    clean = clean.dropna(
        subset=(
            MARKET_FEATURES
            +
            [
                "representative_headline",
                "nextday_target"
            ]
        )
    ).reset_index(drop=True)

    # -----------------------------------------
    # SUMMARY
    # -----------------------------------------

    target_counts = (
        clean[
            "nextday_target"
        ]
        .value_counts()
    )

    down = int(
        target_counts.get(
            0,
            0
        )
    )

    up = int(
        target_counts.get(
            1,
            0
        )
    )

    summary = {

        "symbol": symbol,

        "market_rows":
            len(market),

        "news_dates":
            len(news),

        "merged_rows":
            len(clean),

        "down":
            down,

        "up":
            up,

        "start_date":
            clean["date"].min()
            if len(clean)
            else None,

        "end_date":
            clean["date"].max()
            if len(clean)
            else None
    }

    print(
        "Target DOWN:",
        down
    )

    print(
        "Target UP:",
        up
    )

    return clean, summary


# =========================================================
# PROCESS ALL STOCKS
# =========================================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

all_datasets = []
summaries = []

for symbol in STOCKS:

    try:
        dataset, summary = process_stock(symbol)
    except Exception as e:
        print(
            f"\nERROR processing {symbol}: {e}"
        )
        continue

    if dataset is not None:

        all_datasets.append(
            dataset
        )

    if summary is not None:

        summaries.append(
            summary
        )


# =========================================================
# COMBINE DATA
# =========================================================

if not all_datasets:

    raise RuntimeError(
        "No stock datasets created."
    )

combined = pd.concat(
    all_datasets,
    ignore_index=True
)

combined = combined.sort_values(
    [
        "symbol",
        "date"
    ]
).reset_index(drop=True)


# =========================================================
# SAVE COMBINED DATASET
# =========================================================

combined_path = (
    PROCESSED_DIR /
    "all_stocks_multimodal.csv"
)

combined.to_csv(
    combined_path,
    index=False
)


# =========================================================
# SAVE SUMMARY
# =========================================================

summary_df = pd.DataFrame(
    summaries
)

summary_path = (
    PROCESSED_DIR /
    "all_stocks_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# =========================================================
# FINAL REPORT
# =========================================================

print("\n\n================================")
print("ALL STOCKS COMPLETE")
print("================================")

print("\nSummary:")

print(
    summary_df[
        [
            "symbol",
            "market_rows",
            "news_dates",
            "merged_rows",
            "down",
            "up"
        ]
    ].to_string(
        index=False
    )
)

print("\nTotal multimodal samples:")
print(
    len(combined)
)

print("\nOverall target distribution:")

print(
    combined[
        "nextday_target"
    ]
    .value_counts()
    .sort_index()
)

print("\nDate range:")

print(
    combined["date"].min(),
    "to",
    combined["date"].max()
)

print("\nSaved:")
print(combined_path)
print(summary_path)