from pathlib import Path
import re
import pandas as pd


INPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_strict.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_final.csv"
)


df = pd.read_csv(INPUT_FILE)


# =========================================================
# COMPANY/TICKER PAIRS
# =========================================================

REPLACEMENTS = {

    "AAPL": ("Apple", "TSLA", "Tesla"),
    "AMT": ("American Tower", "PLD", "Prologis"),
    "ATVI": ("Activision Blizzard", "NFLX", "Netflix"),
    "BIO": ("Bio-Rad", "JNJ", "Johnson & Johnson"),
    "JNJ": ("Johnson & Johnson", "BIO", "Bio-Rad"),
    "NDAQ": ("Nasdaq Inc", "SCHW", "Charles Schwab"),
    "NFLX": ("Netflix", "ATVI", "Activision Blizzard"),
    "NVDA": ("Nvidia", "AAPL", "Apple"),
    "PLD": ("Prologis", "AMT", "American Tower"),
    "SBUX": ("Starbucks", "NFLX", "Netflix"),
    "SCHW": ("Charles Schwab", "NDAQ", "Nasdaq Inc"),
    "TSLA": ("Tesla", "AAPL", "Apple")
}


# =========================================================
# FIX ENTITY TICKER CONSISTENCY
# =========================================================

def repair_entity(row):

    text = row.get(
        "entity_swap_strict"
    )

    if pd.isna(text):
        return None

    symbol = row["symbol"]

    if symbol not in REPLACEMENTS:
        return None

    _, new_ticker, _ = (
        REPLACEMENTS[symbol]
    )

    # Replace remaining original ticker.
    text = re.sub(
        rf"\b{re.escape(symbol)}\b",
        new_ticker,
        str(text)
    )

    return text


df[
    "entity_swap_final"
] = df.apply(
    repair_entity,
    axis=1
)


# =========================================================
# ENTITY FINAL VALIDATION
# =========================================================

def entity_final_valid(row):

    text = row[
        "entity_swap_final"
    ]

    if pd.isna(text):
        return False

    original_symbol = row["symbol"]

    # Original ticker must not remain.
    if re.search(
        rf"\b{re.escape(original_symbol)}\b",
        str(text)
    ):
        return False

    return True


df[
    "entity_valid_final"
] = df.apply(
    entity_final_valid,
    axis=1
)


df[
    "entity_swap_final"
] = df[
    "entity_swap_final"
].where(
    df[
        "entity_valid_final"
    ]
)


# =========================================================
# SENTIMENT QUALITY CONTROL
# =========================================================
#
# We reject headlines containing multiple conflicting
# direction cues because changing only one of them
# no longer isolates a single semantic factor.
# =========================================================

DIRECTION_TERMS = [

    r"\brises?\b",
    r"\brose\b",

    r"\bfalls?\b",
    r"\bfell\b",

    r"\bjumps?\b",
    r"\bjumped\b",

    r"\bdrops?\b",
    r"\bdropped\b",

    r"\bsurges?\b",
    r"\bsurged\b",

    r"\bplunges?\b",
    r"\bplunged\b",

    r"\bsoars?\b",
    r"\bsoared\b",

    r"\bbeats? estimates\b",
    r"\bbeat estimates\b",

    r"\bmiss(?:es|ed)? estimates\b",

    r"\bupgrades?\b",
    r"\bupgraded\b",

    r"\bdowngrades?\b",
    r"\bdowngraded\b",

    r"\braises? guidance\b",
    r"\braised guidance\b",

    r"\bcuts? guidance\b",
    r"\bcut guidance\b"
]


def count_direction_cues(text):

    text = str(text)

    total = 0

    for pattern in DIRECTION_TERMS:

        total += len(
            re.findall(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        )

    return total


def sentiment_final_valid(row):

    changed = row[
        "sentiment_flip_strict"
    ]

    if pd.isna(changed):
        return False

    original = str(
        row["original_headline"]
    )

    # We want one isolated direction cue.
    if count_direction_cues(
        original
    ) != 1:
        return False

    # Avoid common contradiction-producing contexts.
    reject_terms = [

        "record high",
        "record low",

        "leads chip makers higher",
        "leads stocks higher",
        "leads market higher",

        "leads chip makers lower",
        "leads stocks lower",
        "leads market lower"
    ]

    original_lower = (
        original.lower()
    )

    if any(
        term in original_lower
        for term in reject_terms
    ):
        return False

    return True


df[
    "sentiment_valid_final"
] = df.apply(
    sentiment_final_valid,
    axis=1
)


df[
    "sentiment_flip_final"
] = df[
    "sentiment_flip_strict"
].where(
    df[
        "sentiment_valid_final"
    ]
)


# =========================================================
# NUMERIC FINAL SET
# =========================================================
#
# The strict financial-context filter from 27B is already
# relatively conservative.
# =========================================================

df[
    "numeric_change_final"
] = df[
    "numeric_change_strict"
]


df[
    "numeric_valid_final"
] = df[
    "numeric_change_final"
].notna()


# =========================================================
# REMOVE EXACT DUPLICATE COUNTERFACTUAL PAIRS
# =========================================================
#
# We keep the original rows in the master dataframe,
# but mark whether each original/perturbed text pair
# represents a unique counterfactual.
# =========================================================

def mark_unique_pairs(
    original_col,
    changed_col
):

    valid = df[
        changed_col
    ].notna()

    key = (
        df[
            original_col
        ].astype(str)
        +
        " ||| "
        +
        df[
            changed_col
        ].astype(str)
    )

    duplicated = (
        key.duplicated(
            keep="first"
        )
    )

    return (
        valid
        &
        ~duplicated
    )


df[
    "entity_unique_final"
] = mark_unique_pairs(
    "original_headline",
    "entity_swap_final"
)

df[
    "sentiment_unique_final"
] = mark_unique_pairs(
    "original_headline",
    "sentiment_flip_final"
)

df[
    "numeric_unique_final"
] = mark_unique_pairs(
    "original_headline",
    "numeric_change_final"
)


# =========================================================
# FINAL COUNTS
# =========================================================

entity_count = int(
    df[
        "entity_unique_final"
    ].sum()
)

sentiment_count = int(
    df[
        "sentiment_unique_final"
    ].sum()
)

numeric_count = int(
    df[
        "numeric_unique_final"
    ].sum()
)


print("\n================================")
print("FINAL CONTROLLED COVERAGE")
print("================================")

print(
    "Entity:",
    entity_count
)

print(
    "Sentiment:",
    sentiment_count
)

print(
    "Numeric:",
    numeric_count
)


# =========================================================
# EXAMPLES
# =========================================================

def show_examples(
    changed_column,
    valid_column,
    title,
    n=10
):

    subset = df[
        df[
            valid_column
        ]
    ]


    print("\n================================")
    print(title)
    print("================================")


    for _, row in (
        subset.head(n)
        .iterrows()
    ):

        print("\nORIGINAL:")
        print(
            row[
                "original_headline"
            ]
        )

        print("PERTURBED:")
        print(
            row[
                changed_column
            ]
        )


show_examples(
    "entity_swap_final",
    "entity_unique_final",
    "FINAL ENTITY EXAMPLES"
)

show_examples(
    "sentiment_flip_final",
    "sentiment_unique_final",
    "FINAL SENTIMENT EXAMPLES"
)

show_examples(
    "numeric_change_final",
    "numeric_unique_final",
    "FINAL NUMERIC EXAMPLES"
)


# =========================================================
# SAVE
# =========================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nStep 27C complete.")