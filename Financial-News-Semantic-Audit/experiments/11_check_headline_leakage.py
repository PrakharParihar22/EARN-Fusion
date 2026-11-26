from pathlib import Path
import pandas as pd


INPUT = Path(
    "data/processed/all_stocks_with_split.csv"
)

df = pd.read_csv(INPUT)

df["date"] = pd.to_datetime(df["date"])

df["headline_clean"] = (
    df["representative_headline"]
    .astype(str)
    .str.lower()
    .str.strip()
)


print("\n================================")
print("HEADLINE LEAKAGE CHECK")
print("================================")

print("\nTotal rows:")
print(len(df))

print("\nUnique headlines:")
print(df["headline_clean"].nunique())

print("\nDuplicate headline rows:")
print(
    df["headline_clean"]
    .duplicated()
    .sum()
)


# =============================================
# HEADLINE SETS
# =============================================

train_set = set(
    df[
        df["split"] == "train"
    ]["headline_clean"]
)

val_set = set(
    df[
        df["split"] == "validation"
    ]["headline_clean"]
)

test_set = set(
    df[
        df["split"] == "test"
    ]["headline_clean"]
)


# =============================================
# OVERLAPS
# =============================================

train_val_overlap = (
    train_set & val_set
)

train_test_overlap = (
    train_set & test_set
)

val_test_overlap = (
    val_set & test_set
)


print("\n================================")
print("CROSS-SPLIT OVERLAP")
print("================================")

print(
    "Train ↔ Validation:",
    len(train_val_overlap)
)

print(
    "Train ↔ Test:",
    len(train_test_overlap)
)

print(
    "Validation ↔ Test:",
    len(val_test_overlap)
)


# =============================================
# CHECK SAME HEADLINE ON MULTIPLE DATES
# =============================================

headline_dates = (
    df.groupby("headline_clean")["date"]
    .nunique()
)

multi_date = headline_dates[
    headline_dates > 1
]

print("\n================================")
print("HEADLINES REPEATED ACROSS DATES")
print("================================")

print(
    "Repeated on multiple dates:",
    len(multi_date)
)


# =============================================
# CHECK SAME HEADLINE ACROSS STOCKS
# =============================================

headline_stocks = (
    df.groupby("headline_clean")["symbol"]
    .nunique()
)

multi_stock = headline_stocks[
    headline_stocks > 1
]

print("\n================================")
print("HEADLINES SHARED ACROSS STOCKS")
print("================================")

print(
    "Shared across multiple stocks:",
    len(multi_stock)
)


# =============================================
# SHOW TRAIN/TEST LEAKAGE EXAMPLES
# =============================================

if train_test_overlap:

    print("\n================================")
    print("EXAMPLE TRAIN-TEST OVERLAPS")
    print("================================")

    for headline in list(
        train_test_overlap
    )[:10]:

        print("\nHEADLINE:")
        print(headline)

        print(
            df[
                df["headline_clean"]
                == headline
            ][
                [
                    "symbol",
                    "date",
                    "split",
                    "nextday_target"
                ]
            ]
        )


print("\nCheck complete.")