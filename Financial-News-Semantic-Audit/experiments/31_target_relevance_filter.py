from pathlib import Path
import re
import difflib
import pandas as pd


INPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_final.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_target_relevant.csv"
)


# =========================================================
# TARGET COMPANY ALIASES
# =========================================================

ALIASES = {

    "AAPL": [
        "Apple",
        "AAPL"
    ],

    "AMT": [
        "American Tower",
        "AMT"
    ],

    "ATVI": [
        "Activision Blizzard",
        "Activision",
        "ATVI"
    ],

    "BIO": [
        "Bio-Rad",
        "Bio Rad",
        "BIO"
    ],

    "JNJ": [
        "Johnson & Johnson",
        "J&J",
        "JNJ"
    ],

    "NDAQ": [
        "Nasdaq Inc",
        "Nasdaq, Inc.",
        "NDAQ"
    ],

    "NFLX": [
        "Netflix",
        "NFLX"
    ],

    "NVDA": [
        "Nvidia",
        "NVIDIA",
        "NVDA"
    ],

    "PLD": [
        "Prologis",
        "PLD"
    ],

    "SBUX": [
        "Starbucks",
        "SBUX"
    ],

    "SCHW": [
        "Charles Schwab",
        "Schwab",
        "SCHW"
    ],

    "TSLA": [
        "Tesla",
        "TSLA"
    ]
}


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)

print("\n================================")
print("INPUT")
print("================================")

print("Rows:", len(df))

print(
    "Entity before:",
    df["entity_unique_final"].sum()
)

print(
    "Sentiment before:",
    df["sentiment_unique_final"].sum()
)

print(
    "Numeric before:",
    df["numeric_unique_final"].sum()
)


# =========================================================
# HELPER: TARGET MENTION
# =========================================================

def target_present(
    text,
    symbol
):

    if pd.isna(text):
        return False

    text = str(text)

    for alias in ALIASES[
        symbol
    ]:

        pattern = re.compile(
            r"\b"
            +
            re.escape(alias)
            +
            r"\b",
            flags=re.IGNORECASE
        )

        if pattern.search(text):
            return True

    return False


# =========================================================
# LOCATE CHANGED REGION
# =========================================================

def changed_region(
    original,
    perturbed
):

    original = str(original)
    perturbed = str(perturbed)

    matcher = difflib.SequenceMatcher(
        None,
        original,
        perturbed
    )

    changed_positions = []

    for (
        tag,
        i1,
        i2,
        j1,
        j2
    ) in matcher.get_opcodes():

        if tag != "equal":

            changed_positions.append(
                (
                    i1,
                    i2
                )
            )


    if not changed_positions:
        return None


    start = min(
        x[0]
        for x in changed_positions
    )

    end = max(
        x[1]
        for x in changed_positions
    )


    return (
        start,
        end
    )


# =========================================================
# LOCAL TARGET CHECK
# =========================================================

def target_near_change(
    original,
    perturbed,
    symbol,
    chars_before,
    chars_after
):

    region = changed_region(
        original,
        perturbed
    )

    if region is None:
        return False


    start, end = region


    left = max(
        0,
        start - chars_before
    )

    right = min(
        len(original),
        end + chars_after
    )


    context = original[
        left:right
    ]


    return target_present(
        context,
        symbol
    )


# =========================================================
# ENTITY
# =========================================================
#
# Existing entity generation already requires the target
# entity itself to be replaced.
# =========================================================

df[
    "entity_target_relevant"
] = (
    df[
        "entity_unique_final"
    ]
)


# =========================================================
# SENTIMENT
# =========================================================
#
# Target company should occur very close to the changed
# direction expression, usually BEFORE it:
#
# Tesla Stock Fell
# Activision Stock Rose
# Nvidia Stock Drops
#
# This rejects:
#
# Blackberry stock falls, Activision investigated
# =========================================================

def sentiment_target_relevant(
    row
):

    if not bool(
        row[
            "sentiment_unique_final"
        ]
    ):
        return False


    return target_near_change(

        row[
            "original_headline"
        ],

        row[
            "sentiment_flip_final"
        ],

        row[
            "symbol"
        ],

        chars_before=70,

        chars_after=5
    )


df[
    "sentiment_target_relevant"
] = df.apply(
    sentiment_target_relevant,
    axis=1
)


# =========================================================
# NUMERIC
# =========================================================
#
# Numbers may be farther from the entity:
#
# Apple ... $3 trillion market cap
# Nvidia ... $40 billion in sales
# American Tower ... valued at $10.1 billion
#
# Hence a somewhat larger context window.
# =========================================================

def numeric_target_relevant(
    row
):

    if not bool(
        row[
            "numeric_unique_final"
        ]
    ):
        return False


    return target_near_change(

        row[
            "original_headline"
        ],

        row[
            "numeric_change_final"
        ],

        row[
            "symbol"
        ],

        chars_before=120,

        chars_after=20
    )


df[
    "numeric_target_relevant"
] = df.apply(
    numeric_target_relevant,
    axis=1
)


# =========================================================
# FINAL TEXT COLUMNS
# =========================================================

df[
    "entity_swap_relevant"
] = df[
    "entity_swap_final"
].where(
    df[
        "entity_target_relevant"
    ]
)


df[
    "sentiment_flip_relevant"
] = df[
    "sentiment_flip_final"
].where(
    df[
        "sentiment_target_relevant"
    ]
)


df[
    "numeric_change_relevant"
] = df[
    "numeric_change_final"
].where(
    df[
        "numeric_target_relevant"
    ]
)


# =========================================================
# FINAL COUNTS
# =========================================================

entity_count = int(
    df[
        "entity_target_relevant"
    ].sum()
)

sentiment_count = int(
    df[
        "sentiment_target_relevant"
    ].sum()
)

numeric_count = int(
    df[
        "numeric_target_relevant"
    ].sum()
)


print("\n================================")
print("TARGET-RELEVANT COVERAGE")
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
# COVERAGE BY STOCK
# =========================================================

coverage = (

    df.groupby(
        "symbol"
    )

    .agg(

        rows=(
            "row_id",
            "size"
        ),

        entity=(
            "entity_target_relevant",
            "sum"
        ),

        sentiment=(
            "sentiment_target_relevant",
            "sum"
        ),

        numeric=(
            "numeric_target_relevant",
            "sum"
        )
    )
)


print("\n================================")
print("COVERAGE BY STOCK")
print("================================")

print(
    coverage.to_string()
)


# =========================================================
# EXAMPLES
# =========================================================

def show_examples(
    condition_column,
    text_column,
    title,
    n=10
):

    subset = df[
        df[
            condition_column
        ]
    ]


    print("\n================================")
    print(title)
    print("================================")


    for _, row in (
        subset.head(n)
        .iterrows()
    ):

        print(
            f"\n[{row['symbol']}]"
        )

        print("ORIGINAL:")

        print(
            row[
                "original_headline"
            ]
        )

        print("PERTURBED:")

        print(
            row[
                text_column
            ]
        )


show_examples(
    "entity_target_relevant",
    "entity_swap_relevant",
    "ENTITY"
)

show_examples(
    "sentiment_target_relevant",
    "sentiment_flip_relevant",
    "SENTIMENT"
)

show_examples(
    "numeric_target_relevant",
    "numeric_change_relevant",
    "NUMERIC"
)


# =========================================================
# SAVE
# =========================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

coverage.to_csv(
    "semantic_audit/"
    "target_relevant_coverage.csv"
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nStep 27D complete.")