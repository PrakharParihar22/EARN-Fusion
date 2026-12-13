from pathlib import Path
import re
import difflib
import pandas as pd


INPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_target_relevant.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_verified.csv"
)


df = pd.read_csv(INPUT_FILE)


# =========================================================
# TARGET ALIASES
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
        "Nasdaq",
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
# TEXT HELPERS
# =========================================================

def target_present(
    text,
    symbol
):

    text = str(text)

    for alias in ALIASES[
        symbol
    ]:

        if re.search(
            r"\b"
            +
            re.escape(alias)
            +
            r"\b",
            text,
            flags=re.IGNORECASE
        ):

            return True

    return False


def changed_position(
    original,
    changed
):

    matcher = difflib.SequenceMatcher(
        None,
        str(original),
        str(changed)
    )

    positions = []

    for (
        tag,
        i1,
        i2,
        j1,
        j2
    ) in matcher.get_opcodes():

        if tag != "equal":

            positions.append(
                (
                    i1,
                    i2
                )
            )

    if not positions:
        return None

    return (
        min(x[0] for x in positions),
        max(x[1] for x in positions)
    )


# =========================================================
# FIND CLAUSE CONTAINING CHANGE
# =========================================================

def changed_clause(
    original,
    changed
):

    original = str(original)

    region = changed_position(
        original,
        changed
    )

    if region is None:
        return None

    start, end = region


    # Clause boundaries.
    boundaries = [
        ";",
        ".",
        "!",
        "?",
        "|"
    ]


    left = 0

    for char in boundaries:

        pos = original.rfind(
            char,
            0,
            start
        )

        if pos >= left:
            left = pos + 1


    right = len(original)

    for char in boundaries:

        pos = original.find(
            char,
            end
        )

        if (
            pos != -1
            and
            pos < right
        ):
            right = pos


    return original[
        left:right
    ].strip()


# =========================================================
# NUMERIC CLAUSE OWNERSHIP
# =========================================================

def numeric_verified(
    row
):

    changed = row.get(
        "numeric_change_relevant"
    )

    if pd.isna(changed):
        return False


    clause = changed_clause(
        row[
            "original_headline"
        ],
        changed
    )


    if clause is None:
        return False


    return target_present(
        clause,
        row["symbol"]
    )


df[
    "numeric_verified"
] = df.apply(
    numeric_verified,
    axis=1
)


df[
    "numeric_change_verified"
] = df[
    "numeric_change_relevant"
].where(
    df[
        "numeric_verified"
    ]
)


# =========================================================
# SENTIMENT TYPES ALLOWED
# =========================================================

CLEAR_SENTIMENT_PATTERNS = [

    # Stock/share movement
    r"\b(?:stock|shares?)\s+"
    r"(?:rises?|rose|falls?|fell|"
    r"jumps?|jumped|drops?|dropped|"
    r"surges?|surged|plunges?|plunged)\b",

    # Company directly followed by movement
    r"\b(?:rises?|rose|falls?|fell|"
    r"jumps?|jumped|drops?|dropped|"
    r"surges?|surged|plunges?|plunged)\b",

    # Earnings
    r"\b(?:beats?|beat|misses|missed)"
    r"\s+(?:estimates|expectations)\b",

    # Guidance
    r"\b(?:raises?|raised|cuts?|cut)"
    r"\s+guidance\b",

    # Explicit analyst upgrade/downgrade constructions
    r"\b(?:upgraded|downgraded)\s+by\b"
]


# =========================================================
# SENTIMENT CLAUSE OWNERSHIP
# =========================================================

def sentiment_verified(
    row
):

    changed = row.get(
        "sentiment_flip_relevant"
    )

    if pd.isna(changed):
        return False


    original = str(
        row[
            "original_headline"
        ]
    )


    clause = changed_clause(
        original,
        changed
    )


    if clause is None:
        return False


    # Changed clause must mention
    # the predicted company.
    if not target_present(
        clause,
        row["symbol"]
    ):

        return False


    # Reject ambiguous technical-rating phrases.
    reject = [

        "relative strength upgrade",
        "relative strength downgrade",

        "key upgrade",
        "key downgrade",

        "technical upgrade",
        "technical downgrade"
    ]


    lower = clause.lower()


    if any(
        x in lower
        for x in reject
    ):

        return False


    # At least one explicit financial
    # direction structure must occur.
    for pattern in (
        CLEAR_SENTIMENT_PATTERNS
    ):

        if re.search(
            pattern,
            clause,
            flags=re.IGNORECASE
        ):

            return True


    return False


df[
    "sentiment_verified"
] = df.apply(
    sentiment_verified,
    axis=1
)


df[
    "sentiment_flip_verified"
] = df[
    "sentiment_flip_relevant"
].where(
    df[
        "sentiment_verified"
    ]
)


# =========================================================
# ENTITY
# =========================================================
#
# Entity substitutions were already explicitly tied
# to the target-company mention, so retain them.
# =========================================================

df[
    "entity_verified"
] = df[
    "entity_target_relevant"
]


df[
    "entity_swap_verified"
] = df[
    "entity_swap_relevant"
].where(
    df[
        "entity_verified"
    ]
)


# =========================================================
# REMOVE DUPLICATE COUNTERFACTUAL PAIRS
# =========================================================

def unique_pair_mask(
    changed_column,
    valid_column
):

    valid = df[
        valid_column
    ].astype(bool)


    key = (

        df[
            "original_headline"
        ].astype(str)

        +

        " ||| "

        +

        df[
            changed_column
        ].astype(str)
    )


    return (
        valid
        &
        ~key.duplicated(
            keep="first"
        )
    )


df[
    "entity_final_use"
] = unique_pair_mask(
    "entity_swap_verified",
    "entity_verified"
)


df[
    "sentiment_final_use"
] = unique_pair_mask(
    "sentiment_flip_verified",
    "sentiment_verified"
)


df[
    "numeric_final_use"
] = unique_pair_mask(
    "numeric_change_verified",
    "numeric_verified"
)


# =========================================================
# COUNTS
# =========================================================

print("\n================================")
print("FINAL VERIFIED COVERAGE")
print("================================")


for name in [

    "entity_final_use",
    "sentiment_final_use",
    "numeric_final_use"

]:

    print(
        name,
        ":",
        int(
            df[name].sum()
        )
    )


# =========================================================
# STOCK COVERAGE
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
            "entity_final_use",
            "sum"
        ),

        sentiment=(
            "sentiment_final_use",
            "sum"
        ),

        numeric=(
            "numeric_final_use",
            "sum"
        )
    )
)


print("\n================================")
print("VERIFIED COVERAGE BY STOCK")
print("================================")

print(
    coverage.to_string()
)


# =========================================================
# PRINT EVERYTHING SMALL
# =========================================================

def print_set(
    valid_col,
    changed_col,
    title
):

    subset = df[
        df[
            valid_col
        ]
    ]


    print("\n================================")
    print(title)
    print("================================")


    for _, row in (
        subset.iterrows()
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
                changed_col
            ]
        )


# Only small sets printed in full
print_set(
    "sentiment_final_use",
    "sentiment_flip_verified",
    "FINAL SENTIMENT"
)

print_set(
    "numeric_final_use",
    "numeric_change_verified",
    "FINAL NUMERIC"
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
    "verified_semantic_coverage.csv"
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nStep 27E complete.")