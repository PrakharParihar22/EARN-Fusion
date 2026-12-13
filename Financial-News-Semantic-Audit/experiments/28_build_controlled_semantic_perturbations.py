from pathlib import Path
import re
import numpy as np
import pandas as pd


# =========================================================
# SETTINGS
# =========================================================

SEED = 42

INPUT_FILE = Path(
    "semantic_audit/"
    "structural_audit_controls_strict.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations.csv"
)

rng = np.random.default_rng(SEED)


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)


print("\n================================")
print("CONTROLLED AUDIT COHORT")
print("================================")

print("Rows:", len(df))
print("Stocks:", df["symbol"].nunique())


# =========================================================
# COMPANY ALIASES
# =========================================================
#
# We deliberately use conservative aliases.
# Generic/ambiguous terms are avoided when possible.
# =========================================================

COMPANIES = {

    "AAPL": {
        "names": ["Apple"],
        "replacement": "Tesla",
        "replacement_ticker": "TSLA"
    },

    "AMT": {
        "names": ["American Tower"],
        "replacement": "Prologis",
        "replacement_ticker": "PLD"
    },

    "ATVI": {
        "names": [
            "Activision Blizzard",
            "Activision"
        ],
        "replacement": "Netflix",
        "replacement_ticker": "NFLX"
    },

    "BIO": {
        "names": [
            "Bio-Rad",
            "Bio Rad"
        ],
        "replacement": "Johnson & Johnson",
        "replacement_ticker": "JNJ"
    },

    "JNJ": {
        "names": [
            "Johnson & Johnson",
            "J&J"
        ],
        "replacement": "Bio-Rad",
        "replacement_ticker": "BIO"
    },

    "NDAQ": {
        # Avoid generic "Nasdaq" because it may mean
        # the index/exchange rather than Nasdaq Inc.
        "names": [
            "Nasdaq Inc",
            "Nasdaq, Inc."
        ],
        "replacement": "Charles Schwab",
        "replacement_ticker": "SCHW"
    },

    "NFLX": {
        "names": ["Netflix"],
        "replacement": "Activision Blizzard",
        "replacement_ticker": "ATVI"
    },

    "NVDA": {
        "names": ["Nvidia", "NVIDIA"],
        "replacement": "Apple",
        "replacement_ticker": "AAPL"
    },

    "PLD": {
        "names": ["Prologis"],
        "replacement": "American Tower",
        "replacement_ticker": "AMT"
    },

    "SBUX": {
        "names": ["Starbucks"],
        "replacement": "Netflix",
        "replacement_ticker": "NFLX"
    },

    "SCHW": {
        "names": [
            "Charles Schwab",
            "Schwab"
        ],
        "replacement": "Nasdaq Inc",
        "replacement_ticker": "NDAQ"
    },

    "TSLA": {
        "names": ["Tesla"],
        "replacement": "Apple",
        "replacement_ticker": "AAPL"
    }
}


# =========================================================
# ENTITY SWAP
# =========================================================

def entity_swap(
    headline,
    symbol
):

    config = COMPANIES.get(
        symbol
    )

    if config is None:
        return None, None, None


    # -----------------------------------------
    # First try company names
    # -----------------------------------------

    for alias in config["names"]:

        pattern = re.compile(
            re.escape(alias),
            flags=re.IGNORECASE
        )

        if pattern.search(headline):

            changed = pattern.sub(
                config["replacement"],
                headline,
                count=1
            )

            if changed != headline:

                return (
                    changed,
                    alias,
                    config["replacement"]
                )


    # -----------------------------------------
    # Then exact uppercase ticker
    # -----------------------------------------

    ticker_pattern = re.compile(
        r"\b"
        +
        re.escape(symbol)
        +
        r"\b"
    )


    if ticker_pattern.search(headline):

        changed = ticker_pattern.sub(
            config[
                "replacement_ticker"
            ],
            headline,
            count=1
        )

        return (
            changed,
            symbol,
            config[
                "replacement_ticker"
            ]
        )


    return None, None, None


# =========================================================
# SENTIMENT / DIRECTION FLIPS
# =========================================================
#
# Longer/specific phrases are checked first.
# Only ONE transformation is applied.
# =========================================================

SENTIMENT_FLIPS = [

    ("beats estimates", "misses estimates"),
    ("beat estimates", "miss estimates"),

    ("misses estimates", "beats estimates"),
    ("missed estimates", "beat estimates"),

    ("beats expectations", "misses expectations"),
    ("beat expectations", "miss expectations"),

    ("misses expectations", "beats expectations"),
    ("missed expectations", "beat expectations"),

    ("raises guidance", "cuts guidance"),
    ("raised guidance", "cut guidance"),

    ("cuts guidance", "raises guidance"),
    ("cut guidance", "raised guidance"),

    ("record high", "record low"),
    ("record low", "record high"),

    ("upgrades", "downgrades"),
    ("upgrade", "downgrade"),

    ("downgrades", "upgrades"),
    ("downgrade", "upgrade"),

    ("surges", "plunges"),
    ("surged", "plunged"),

    ("plunges", "surges"),
    ("plunged", "surged"),

    ("soars", "plunges"),
    ("soared", "plunged"),

    ("jumps", "drops"),
    ("jumped", "dropped"),

    ("drops", "jumps"),
    ("dropped", "jumped"),

    ("rises", "falls"),
    ("rose", "fell"),

    ("falls", "rises"),
    ("fell", "rose"),

    ("climbs", "falls"),
    ("climbed", "fell"),

    ("higher", "lower"),
    ("lower", "higher"),

    ("profits", "losses"),
    ("profit", "loss"),

    ("losses", "profits"),
    ("loss", "profit"),

    ("growth", "decline"),
    ("decline", "growth"),

    ("bullish", "bearish"),
    ("bearish", "bullish")
]


def sentiment_flip(
    headline
):

    for original, replacement in SENTIMENT_FLIPS:

        pattern = re.compile(
            r"\b"
            +
            re.escape(original)
            +
            r"\b",
            flags=re.IGNORECASE
        )


        match = pattern.search(
            headline
        )


        if match:

            changed = (
                headline[
                    :match.start()
                ]
                +
                replacement
                +
                headline[
                    match.end():
                ]
            )


            if changed != headline:

                return (
                    changed,
                    match.group(0),
                    replacement
                )


    return None, None, None


# =========================================================
# NUMERICAL MAGNITUDE CHANGE
# =========================================================

PERCENT_PATTERN = re.compile(
    r"(?P<number>[+-]?\d+(?:\.\d+)?)\s*%"
)


CURRENCY_PATTERN = re.compile(
    r"\$(?P<number>\d+(?:\.\d+)?)"
    r"\s*(?P<unit>billion|million|trillion|[BMT])\b",
    flags=re.IGNORECASE
)


def pretty_number(value):

    if abs(
        value - round(value)
    ) < 1e-8:

        return str(
            int(round(value))
        )

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
    )


def numeric_change(
    headline
):

    # -----------------------------------------
    # Percentage
    # -----------------------------------------

    match = PERCENT_PATTERN.search(
        headline
    )


    if match:

        value = float(
            match.group(
                "number"
            )
        )


        if value != 0:

            # Magnitude changes,
            # direction/sign stays unchanged.
            new_value = (
                np.sign(value)
                *
                abs(value)
                *
                2.0
            )


            original_text = (
                match.group(0)
            )


            new_text = (
                pretty_number(
                    new_value
                )
                +
                "%"
            )


            changed = (
                headline[
                    :match.start()
                ]
                +
                new_text
                +
                headline[
                    match.end():
                ]
            )


            return (
                changed,
                original_text,
                new_text
            )


    # -----------------------------------------
    # Explicit currency magnitude
    # -----------------------------------------

    match = CURRENCY_PATTERN.search(
        headline
    )


    if match:

        value = float(
            match.group(
                "number"
            )
        )


        if value != 0:

            unit = match.group(
                "unit"
            )


            new_value = (
                value * 2.0
            )


            original_text = (
                match.group(0)
            )


            new_text = (
                "$"
                +
                pretty_number(
                    new_value
                )
                +
                " "
                +
                unit
            )


            changed = (
                headline[
                    :match.start()
                ]
                +
                new_text
                +
                headline[
                    match.end():
                ]
            )


            return (
                changed,
                original_text,
                new_text
            )


    return None, None, None


# =========================================================
# APPLY PERTURBATIONS
# =========================================================

entity_text = []
entity_from = []
entity_to = []

sentiment_text = []
sentiment_from = []
sentiment_to = []

numeric_text = []
numeric_from = []
numeric_to = []


for _, row in df.iterrows():

    headline = str(
        row[
            "original_headline"
        ]
    )


    # -----------------------------------------
    # ENTITY
    # -----------------------------------------

    changed, old, new = entity_swap(
        headline,
        row["symbol"]
    )

    entity_text.append(
        changed
    )

    entity_from.append(
        old
    )

    entity_to.append(
        new
    )


    # -----------------------------------------
    # SENTIMENT
    # -----------------------------------------

    changed, old, new = sentiment_flip(
        headline
    )

    sentiment_text.append(
        changed
    )

    sentiment_from.append(
        old
    )

    sentiment_to.append(
        new
    )


    # -----------------------------------------
    # NUMERIC MAGNITUDE
    # -----------------------------------------

    changed, old, new = numeric_change(
        headline
    )

    numeric_text.append(
        changed
    )

    numeric_from.append(
        old
    )

    numeric_to.append(
        new
    )


df[
    "entity_swap_headline"
] = entity_text

df[
    "entity_original"
] = entity_from

df[
    "entity_replacement"
] = entity_to


df[
    "sentiment_flip_headline"
] = sentiment_text

df[
    "sentiment_original"
] = sentiment_from

df[
    "sentiment_replacement"
] = sentiment_to


df[
    "numeric_change_headline"
] = numeric_text

df[
    "numeric_original"
] = numeric_from

df[
    "numeric_replacement"
] = numeric_to


# =========================================================
# VALIDITY CHECKS
# =========================================================

entity_valid = (
    df[
        "entity_swap_headline"
    ].notna()
)

sentiment_valid = (
    df[
        "sentiment_flip_headline"
    ].notna()
)

numeric_valid = (
    df[
        "numeric_change_headline"
    ].notna()
)


print("\n================================")
print("PERTURBATION COVERAGE")
print("================================")

print(
    "Entity swap:",
    entity_valid.sum(),
    "/",
    len(df)
)

print(
    "Sentiment flip:",
    sentiment_valid.sum(),
    "/",
    len(df)
)

print(
    "Numeric magnitude:",
    numeric_valid.sum(),
    "/",
    len(df)
)


# =========================================================
# COVERAGE BY STOCK
# =========================================================

coverage = (

    df.assign(

        entity_valid=
            entity_valid.astype(int),

        sentiment_valid=
            sentiment_valid.astype(int),

        numeric_valid=
            numeric_valid.astype(int)
    )

    .groupby(
        "symbol"
    )

    .agg(

        rows=(
            "row_id",
            "size"
        ),

        entity=(
            "entity_valid",
            "sum"
        ),

        sentiment=(
            "sentiment_valid",
            "sum"
        ),

        numeric=(
            "numeric_valid",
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

def print_examples(
    column,
    title,
    n=5
):

    subset = df[
        df[column].notna()
    ]


    print("\n================================")
    print(title)
    print("================================")


    for _, row in (
        subset.head(n)
        .iterrows()
    ):

        print(
            "\nORIGINAL:"
        )

        print(
            row[
                "original_headline"
            ]
        )

        print(
            "\nPERTURBED:"
        )

        print(
            row[
                column
            ]
        )


print_examples(
    "entity_swap_headline",
    "ENTITY EXAMPLES"
)

print_examples(
    "sentiment_flip_headline",
    "SENTIMENT EXAMPLES"
)

print_examples(
    "numeric_change_headline",
    "NUMERIC EXAMPLES"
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
    "controlled_semantic_coverage.csv"
)


print("\nSaved:")
print(OUTPUT_FILE)

print(
    "semantic_audit/"
    "controlled_semantic_coverage.csv"
)

print("\nStep 27 complete.")