from pathlib import Path
import pandas as pd
import re
import unicodedata


INPUT = Path(
    "data/processed/all_stocks_with_split.csv"
)

OUTPUT = Path(
    "data/processed/all_stocks_with_split_clean.csv"
)


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT)

df["date"] = pd.to_datetime(
    df["date"]
)


# =========================================================
# NORMALIZE HEADLINES
# =========================================================

def normalize_headline(text):

    text = str(text)

    # Normalize Unicode
    text = unicodedata.normalize(
        "NFKC",
        text
    )

    # Lowercase
    text = text.lower()

    # Collapse whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


df["headline_clean"] = (
    df["representative_headline"]
    .apply(normalize_headline)
)


# =========================================================
# ORIGINAL COUNTS
# =========================================================

print("\n================================")
print("BEFORE CLEANING")
print("================================")

print("Rows:", len(df))

print("\nSplit counts:")
print(
    df["split"].value_counts()
)

print("\nUnique headlines:")
print(
    df["headline_clean"].nunique()
)


# =========================================================
# SPLIT DATA
# =========================================================

train = df[
    df["split"] == "train"
].copy()

validation = df[
    df["split"] == "validation"
].copy()

test = df[
    df["split"] == "test"
].copy()


# =========================================================
# TRAIN HEADLINES
# =========================================================

train_headlines = set(
    train["headline_clean"]
)


# =========================================================
# REMOVE TRAIN -> VALIDATION LEAKAGE
# =========================================================

val_before = len(validation)

validation = validation[
    ~validation[
        "headline_clean"
    ].isin(
        train_headlines
    )
].copy()

val_removed = (
    val_before -
    len(validation)
)


# =========================================================
# CREATE VALIDATION HEADLINE SET
# AFTER CLEANING
# =========================================================

validation_headlines = set(
    validation[
        "headline_clean"
    ]
)


# =========================================================
# REMOVE TRAIN/VALIDATION -> TEST LEAKAGE
# =========================================================

blocked_test_headlines = (
    train_headlines
    |
    validation_headlines
)

test_before = len(test)

test = test[
    ~test[
        "headline_clean"
    ].isin(
        blocked_test_headlines
    )
].copy()

test_removed = (
    test_before -
    len(test)
)


# =========================================================
# RECOMBINE
# =========================================================

clean = pd.concat(
    [
        train,
        validation,
        test
    ],
    ignore_index=True
)

clean = clean.sort_values(
    [
        "date",
        "symbol"
    ]
).reset_index(
    drop=True
)


# =========================================================
# VERIFY NO CROSS-SPLIT OVERLAP
# =========================================================

train_set = set(
    clean[
        clean["split"] == "train"
    ]["headline_clean"]
)

val_set = set(
    clean[
        clean["split"] == "validation"
    ]["headline_clean"]
)

test_set = set(
    clean[
        clean["split"] == "test"
    ]["headline_clean"]
)


print("\n================================")
print("REMOVED")
print("================================")

print(
    "Validation rows removed:",
    val_removed
)

print(
    "Test rows removed:",
    test_removed
)


print("\n================================")
print("AFTER CLEANING")
print("================================")

print("Rows:", len(clean))

print("\nSplit counts:")
print(
    clean["split"].value_counts()
)

print("\nTarget distribution by split:")

for split in [
    "train",
    "validation",
    "test"
]:

    subset = clean[
        clean["split"] == split
    ]

    print(
        f"\n{split.upper()}"
    )

    print(
        subset[
            "nextday_target"
        ]
        .value_counts()
        .sort_index()
    )


print("\n================================")
print("FINAL LEAKAGE CHECK")
print("================================")

print(
    "Train ↔ Validation:",
    len(
        train_set
        &
        val_set
    )
)

print(
    "Train ↔ Test:",
    len(
        train_set
        &
        test_set
    )
)

print(
    "Validation ↔ Test:",
    len(
        val_set
        &
        test_set
    )
)


# =========================================================
# SAVE
# =========================================================

clean = clean.drop(
    columns=[
        "headline_clean"
    ]
)

clean.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved:")
print(OUTPUT)

print("\nCleaning complete.")