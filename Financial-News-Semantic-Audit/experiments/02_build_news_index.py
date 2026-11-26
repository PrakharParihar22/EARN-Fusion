from pathlib import Path
import pandas as pd
import numpy as np
import sys

if len(sys.argv) < 2:
    print('Usage:')
    print('python experiments/02_build_news_index.py "PATH_TO_AAPL_FOLDER"')
    sys.exit()

data_dir = Path(sys.argv[1])

polarity_path = data_dir / "textPolarity.csv"

if not polarity_path.exists():
    raise FileNotFoundError("textPolarity.csv not found")

# --------------------------------------------------
# 1. Load iteration -> date mapping
# --------------------------------------------------

polarity_df = pd.read_csv(polarity_path)

polarity_df = polarity_df.rename(
    columns={"Unnamed: 0": "date"}
)

polarity_df["date"] = pd.to_datetime(
    polarity_df["date"],
    errors="coerce"
)

print("\nTotal polarity rows:", len(polarity_df))
print("Unique dates:", polarity_df["date"].nunique())
print("Duplicate dates:", polarity_df["date"].duplicated().sum())


# --------------------------------------------------
# 2. Collect ALL headlines with their date
# --------------------------------------------------

all_headlines = []

for i in range(len(polarity_df)):

    date = polarity_df.iloc[i]["date"]

    file_path = data_dir / f"headlinesIter{i}.csv"

    if not file_path.exists():
        continue

    try:
        df = pd.read_csv(file_path)
    except Exception:
        continue

    # Skip empty files
    if len(df) == 0:
        continue

    required = [
        "Titles",
        "Positive",
        "Neutral",
        "Negative"
    ]

    if not all(col in df.columns for col in required):
        continue

    temp = df[
        [
            "Titles",
            "Polarity",
            "Positive",
            "Neutral",
            "Negative"
        ]
    ].copy()

    temp["date"] = date
    temp["iteration"] = i

    all_headlines.append(temp)


if not all_headlines:
    raise ValueError("No headline data found.")

headline_df = pd.concat(
    all_headlines,
    ignore_index=True
)

print("\nRaw headline rows:", len(headline_df))


# --------------------------------------------------
# 3. Remove exact duplicate headlines on same date
# --------------------------------------------------

headline_df["Titles"] = (
    headline_df["Titles"]
    .astype(str)
    .str.strip()
)

before = len(headline_df)

headline_df = headline_df.drop_duplicates(
    subset=["date", "Titles"]
)

after = len(headline_df)

print("Removed duplicate date/headline pairs:", before - after)


# --------------------------------------------------
# 4. Build one representative headline per date
# --------------------------------------------------

records = []

for date, group in headline_df.groupby("date"):

    group = group.copy()

    positive_sum = group["Positive"].sum()
    negative_sum = group["Negative"].sum()

    # Paper's rule:
    # determine overall daily direction using total positive vs negative
    if positive_sum >= negative_sum:

        daily_direction = "Positive"

        selected_index = group["Positive"].idxmax()

    else:

        daily_direction = "Negative"

        selected_index = group["Negative"].idxmax()

    selected = group.loc[selected_index]

    records.append({

        "date": date,

        "headline_count": len(group),

        "positive_sum": positive_sum,
        "negative_sum": negative_sum,

        "selected_direction": daily_direction,

        "representative_headline":
            selected["Titles"],

        "representative_polarity":
            selected["Polarity"],

        "positive_score":
            selected["Positive"],

        "neutral_score":
            selected["Neutral"],

        "negative_score":
            selected["Negative"]
    })


news_index = pd.DataFrame(records)

news_index = news_index.sort_values(
    "date"
).reset_index(drop=True)


# --------------------------------------------------
# 5. Add original textPolarity information
# --------------------------------------------------

daily_polarity = (
    polarity_df
    .groupby("date", as_index=False)
    .agg({
        "Polarity": "mean",
        "Highest Category": "first",
        "PosOrNeg": "first"
    })
)

daily_polarity = daily_polarity.rename(
    columns={
        "Polarity": "original_daily_polarity",
        "Highest Category": "original_highest_category",
        "PosOrNeg": "original_pos_or_neg"
    }
)

news_index = news_index.merge(
    daily_polarity,
    on="date",
    how="left"
)


# --------------------------------------------------
# 6. Compare our reconstructed direction
#    with authors' PosOrNeg field
# --------------------------------------------------

news_index["direction_matches_original"] = (
    news_index["selected_direction"]
    .str.lower()
    ==
    news_index["original_pos_or_neg"]
    .astype(str)
    .str.lower()
)


# --------------------------------------------------
# 7. Print results
# --------------------------------------------------

print("\n================================")
print("CLEAN NEWS INDEX")
print("================================")

print("\nShape:")
print(news_index.shape)

print("\nDate range:")
print(
    news_index["date"].min(),
    "to",
    news_index["date"].max()
)

print("\nUnique dates:")
print(news_index["date"].nunique())

print("\nHeadline count statistics:")
print(news_index["headline_count"].describe())

print("\nSelected direction:")
print(
    news_index["selected_direction"]
    .value_counts()
)

print("\nDirection agreement with textPolarity:")
print(
    news_index[
        "direction_matches_original"
    ].value_counts(dropna=False)
)

print("\nFirst 10 selected headlines:")

print(
    news_index[
        [
            "date",
            "headline_count",
            "positive_sum",
            "negative_sum",
            "selected_direction",
            "representative_headline"
        ]
    ].head(10)
)


# --------------------------------------------------
# 8. Save
# --------------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_dir /
    "aapl_news_index.csv"
)

news_index.to_csv(
    output_path,
    index=False
)

print("\nSaved:")
print(output_path)