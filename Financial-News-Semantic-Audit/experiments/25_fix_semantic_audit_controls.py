from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


# =========================================================
# SETTINGS
# =========================================================

SEED = 42

INPUT_FILE = Path(
    "semantic_audit/"
    "structural_audit_controls.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "structural_audit_controls_strict.csv"
)

rng = np.random.default_rng(SEED)


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_headline(text):

    if pd.isna(text):
        return None

    text = str(text)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# LOAD
# =========================================================

audit = pd.read_csv(INPUT_FILE)

audit["date"] = pd.to_datetime(
    audit["date"]
)

audit["original_clean"] = (
    audit["original_headline"]
    .apply(normalize_headline)
)


print("\n================================")
print("AUDIT COHORT")
print("================================")

print("Rows:", len(audit))
print("Stocks:", audit["symbol"].nunique())
print("Folds:", sorted(audit["fold"].unique()))


# =========================================================
# 1. SHUFFLED HEADLINE
# =========================================================

shuffle_text = []
shuffle_symbol = []
shuffle_date = []


for _, row in audit.iterrows():

    candidates = audit[
        (audit["fold"] == row["fold"])
        &
        (
            audit["original_clean"]
            != row["original_clean"]
        )
    ]


    if len(candidates) == 0:

        shuffle_text.append(None)
        shuffle_symbol.append(None)
        shuffle_date.append(pd.NaT)

        continue


    candidate = candidates.iloc[
        rng.integers(len(candidates))
    ]


    shuffle_text.append(
        candidate["original_headline"]
    )

    shuffle_symbol.append(
        candidate["symbol"]
    )

    shuffle_date.append(
        candidate["date"]
    )


audit["shuffled_headline"] = (
    shuffle_text
)

audit["shuffled_source_symbol"] = (
    shuffle_symbol
)

audit["shuffled_source_date"] = (
    shuffle_date
)


# =========================================================
# 2. OTHER-STOCK SAME-DATE NEWS
# =========================================================

other_text = []
other_symbol = []


for _, row in audit.iterrows():

    candidates = audit[
        (audit["fold"] == row["fold"])
        &
        (audit["date"] == row["date"])
        &
        (audit["symbol"] != row["symbol"])
        &
        (
            audit["original_clean"]
            != row["original_clean"]
        )
    ]


    if len(candidates) == 0:

        other_text.append(None)
        other_symbol.append(None)

        continue


    candidate = candidates.iloc[
        rng.integers(len(candidates))
    ]


    other_text.append(
        candidate["original_headline"]
    )

    other_symbol.append(
        candidate["symbol"]
    )


audit["wrong_company_headline"] = (
    other_text
)

audit["wrong_company_source_symbol"] = (
    other_symbol
)


# =========================================================
# 3. TEMPORAL SHIFT
# =========================================================

temporal_text = []
temporal_date = []


for _, row in audit.iterrows():

    candidates = audit[
        (audit["fold"] == row["fold"])
        &
        (audit["symbol"] == row["symbol"])
        &
        (audit["date"] != row["date"])
        &
        (
            audit["original_clean"]
            != row["original_clean"]
        )
    ]


    if len(candidates) == 0:

        temporal_text.append(None)
        temporal_date.append(pd.NaT)

        continue


    candidate = candidates.iloc[
        rng.integers(len(candidates))
    ]


    temporal_text.append(
        candidate["original_headline"]
    )

    temporal_date.append(
        candidate["date"]
    )


audit["temporal_shift_headline"] = (
    temporal_text
)

audit["temporal_shift_source_date"] = (
    temporal_date
)


# =========================================================
# NORMALIZED CHECK COLUMNS
# =========================================================

audit["shuffle_clean"] = (
    audit["shuffled_headline"]
    .apply(normalize_headline)
)

audit["other_clean"] = (
    audit["wrong_company_headline"]
    .apply(normalize_headline)
)

audit["temporal_clean"] = (
    audit["temporal_shift_headline"]
    .apply(normalize_headline)
)


# =========================================================
# COLLISION CHECK
# =========================================================

same_shuffle = (
    audit["original_clean"]
    ==
    audit["shuffle_clean"]
).sum()

same_other = (
    audit["original_clean"]
    ==
    audit["other_clean"]
).sum()

same_temporal = (
    audit["original_clean"]
    ==
    audit["temporal_clean"]
).sum()


print("\n================================")
print("STRICT IDENTITY CHECK")
print("================================")

print(
    "Original = shuffled:",
    same_shuffle
)

print(
    "Original = other-stock:",
    same_other
)

print(
    "Original = temporal:",
    same_temporal
)


# =========================================================
# COVERAGE
# =========================================================

print("\n================================")
print("COVERAGE")
print("================================")

print(
    "Original:",
    audit[
        "original_headline"
    ].notna().sum()
)

print(
    "Shuffled:",
    audit[
        "shuffled_headline"
    ].notna().sum()
)

print(
    "Other-stock:",
    audit[
        "wrong_company_headline"
    ].notna().sum()
)

print(
    "Temporal:",
    audit[
        "temporal_shift_headline"
    ].notna().sum()
)


# =========================================================
# ASSERT STRICT CONDITIONS
# =========================================================

assert same_shuffle == 0

assert same_other == 0

assert same_temporal == 0


# =========================================================
# EXTRA STRUCTURAL CHECKS
# =========================================================

wrong_symbol_check = (
    audit[
        "wrong_company_source_symbol"
    ]
    ==
    audit["symbol"]
).sum()


same_date_temporal = (
    pd.to_datetime(
        audit[
            "temporal_shift_source_date"
        ]
    )
    ==
    audit["date"]
).sum()


print("\n================================")
print("STRUCTURAL CHECKS")
print("================================")

print(
    "Other-stock source "
    "has same symbol:",
    wrong_symbol_check
)

print(
    "Temporal source "
    "has same date:",
    same_date_temporal
)


assert wrong_symbol_check == 0
assert same_date_temporal == 0


# =========================================================
# REMOVE HELPER COLUMNS
# =========================================================

audit = audit.drop(
    columns=[
        "original_clean",
        "shuffle_clean",
        "other_clean",
        "temporal_clean"
    ]
)


# =========================================================
# SAVE
# =========================================================

audit.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nStrict audit controls ready.")