from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


# =========================================================
# FILES
# =========================================================

MASTER_FILE = Path(
    "data/processed/"
    "all_stocks_with_split_clean_indexed.csv"
)

ROLLING_FILE = Path(
    "results/"
    "rolling_temporal_predictions.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "structural_audit_controls.csv"
)


OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# REPRODUCIBILITY
# =========================================================

SEED = 42

rng = np.random.default_rng(
    SEED
)


def normalize_headline(text):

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

master = pd.read_csv(
    MASTER_FILE
)

rolling = pd.read_csv(
    ROLLING_FILE
)


master["date"] = pd.to_datetime(
    master["date"]
)

rolling["date"] = pd.to_datetime(
    rolling["date"]
)


# =========================================================
# ATTACH ORIGINAL HEADLINE
# =========================================================

audit = rolling.merge(

    master[
        [
            "row_id",
            "symbol",
            "date",
            "representative_headline"
        ]
    ],

    on=[
        "row_id",
        "symbol",
        "date"
    ],

    how="left"
)


assert audit[
    "representative_headline"
].notna().all()


audit = audit.rename(
    columns={
        "representative_headline":
            "original_headline"
    }
)
audit["original_headline_clean"] = (
    audit["original_headline"]
    .apply(normalize_headline)
)


print("\n================================")
print("ROLLING AUDIT COHORT")
print("================================")

print(
    "Rows:",
    len(audit)
)

print(
    "Folds:",
    sorted(
        audit["fold"].unique()
    )
)

print(
    "Stocks:",
    audit["symbol"].nunique()
)


# =========================================================
# SHUFFLED HEADLINE
# =========================================================
#
# Randomly sample a textually different headline
# from the same fold.
# =========================================================

shuffled_headlines = []
shuffled_symbols = []
shuffled_dates = []

for _, row in audit.iterrows():

    candidates = audit[
        (audit["fold"] == row["fold"])
        &
        (
            audit["original_headline_clean"]
            != row["original_headline_clean"]
        )
    ]

    if len(candidates) == 0:

        shuffled_headlines.append(None)
        shuffled_symbols.append(None)
        shuffled_dates.append(pd.NaT)

        continue

    candidate = candidates.iloc[
        rng.integers(
            len(candidates)
        )
    ]

    shuffled_headlines.append(
        candidate[
            "original_headline"
        ]
    )

    shuffled_symbols.append(
        candidate[
            "symbol"
        ]
    )

    shuffled_dates.append(
        candidate[
            "date"
        ]
    )

audit["shuffled_headline"] = shuffled_headlines
audit["shuffled_source_symbol"] = shuffled_symbols
audit["shuffled_source_date"] = shuffled_dates


# =========================================================
# WRONG-COMPANY SAME-DATE HEADLINE
# =========================================================

wrong_company = []

wrong_company_symbol = []


for _, row in audit.iterrows():

    candidates = audit[
        (audit["fold"] == row["fold"])
        &
        (audit["date"] == row["date"])
        &
        (audit["symbol"] != row["symbol"])
    ]


    if len(candidates) == 0:

        wrong_company.append(
            None
        )

        wrong_company_symbol.append(
            None
        )

        continue


    candidate = candidates.iloc[
        rng.integers(
            len(candidates)
        )
    ]


    wrong_company.append(
        candidate[
            "original_headline"
        ]
    )


    wrong_company_symbol.append(
        candidate[
            "symbol"
        ]
    )


audit[
    "wrong_company_headline"
] = wrong_company

audit[
    "wrong_company_source_symbol"
] = wrong_company_symbol


# =========================================================
# TEMPORAL MISALIGNMENT
# =========================================================
#
# Use a headline from the SAME stock,
# but a different date inside the same
# outer-test fold.
#
# This keeps company identity constant
# while changing temporal alignment.
# =========================================================

temporal_headlines = []

temporal_dates = []


for _, row in audit.iterrows():

    candidates = audit[

        (audit["fold"] == row["fold"])

        &

        (audit["symbol"] == row["symbol"])

        &

        (audit["date"] != row["date"])
    ]


    if len(candidates) == 0:

        temporal_headlines.append(
            None
        )

        temporal_dates.append(
            pd.NaT
        )

        continue


    candidate = candidates.iloc[
        rng.integers(
            len(candidates)
        )
    ]


    temporal_headlines.append(
        candidate[
            "original_headline"
        ]
    )

    temporal_dates.append(
        candidate[
            "date"
        ]
    )


audit[
    "temporal_shift_headline"
] = temporal_headlines

audit[
    "temporal_shift_source_date"
] = temporal_dates


# =========================================================
# COVERAGE
# =========================================================

print("\n================================")
print("AUDIT COVERAGE")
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
    "Wrong company:",
    audit[
        "wrong_company_headline"
    ].notna().sum()
)


print(
    "Temporal shift:",
    audit[
        "temporal_shift_headline"
    ].notna().sum()
)


# =========================================================
# SAFETY CHECKS
# =========================================================

audit["shuffled_clean"] = audit[
    "shuffled_headline"
].apply(
    lambda value: normalize_headline(value)
    if pd.notna(value)
    else None
)

audit["wrong_company_clean"] = audit[
    "wrong_company_headline"
].apply(
    lambda value: normalize_headline(value)
    if pd.notna(value)
    else None
)

audit["temporal_clean"] = audit[
    "temporal_shift_headline"
].apply(
    lambda value: normalize_headline(value)
    if pd.notna(value)
    else None
)

same_shuffled = (

    audit["original_headline_clean"]
    ==
    audit["shuffled_clean"]
).sum()


same_wrong_company = (

    audit["original_headline_clean"]
    ==
    audit["wrong_company_clean"]
).sum()


same_temporal = (

    audit["original_headline_clean"]
    ==
    audit["temporal_clean"]
).sum()


print("\n================================")
print("IDENTITY CHECKS")
print("================================")


print(
    "Original = shuffled:",
    same_shuffled
)

print(
    "Original = wrong-company:",
    same_wrong_company
)

print(
    "Original = temporal:",
    same_temporal
)


# =========================================================
# SAVE
# =========================================================

audit = audit.drop(
    columns=[
        "original_headline_clean",
        "shuffled_clean",
        "wrong_company_clean",
        "temporal_clean"
    ]
)

audit.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nStep 24 complete.")