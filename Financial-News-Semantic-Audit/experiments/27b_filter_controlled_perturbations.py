from pathlib import Path
import re
import pandas as pd


INPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_strict.csv"
)


df = pd.read_csv(INPUT_FILE)


# =========================================================
# 1. ENTITY QUALITY FILTER
# =========================================================

# Headlines in which company-name substitution is commonly
# actually changing a fund/product identity rather than
# the company itself.
ENTITY_REJECT_TERMS = [
    " etf",
    "etf ",
    "index fund",
    "mutual fund",
    "largecap",
    "large-cap",
    "smallcap",
    "small-cap"
]


# Famous person/company relations that would create obvious
# contradictions after replacing only the company.
PERSON_COMPANY = {
    "AAPL": [
        "tim cook",
        "steve jobs"
    ],

    "TSLA": [
        "elon musk"
    ],

    "NVDA": [
        "jensen huang"
    ],

    "NFLX": [
        "reed hastings",
        "ted sarandos"
    ],

    "ATVI": [
        "bobby kotick"
    ],

    "SBUX": [
        "howard schultz"
    ],

    "JNJ": [
        "alex gorsky",
        "joaquin duato"
    ]
}


def entity_is_valid(row):

    if pd.isna(
        row["entity_swap_headline"]
    ):
        return False

    headline = str(
        row["original_headline"]
    ).lower()

    # Reject fund/product-like contexts
    if any(
        term in headline
        for term in ENTITY_REJECT_TERMS
    ):
        return False

    # Reject strong company-person dependency
    people = PERSON_COMPANY.get(
        row["symbol"],
        []
    )

    if any(
        person in headline
        for person in people
    ):
        return False

    return True


df["entity_valid_strict"] = (
    df.apply(
        entity_is_valid,
        axis=1
    )
)


# =========================================================
# 2. STRICT SENTIMENT FLIPS
# =========================================================
#
# Regenerate sentiment perturbations instead of trusting
# the broad Step 27 candidate.
# =========================================================

STRICT_SENTIMENT_PATTERNS = [

    # Earnings / expectations
    (
        r"\bbeats estimates\b",
        "misses estimates"
    ),
    (
        r"\bbeat estimates\b",
        "miss estimates"
    ),
    (
        r"\bmisses estimates\b",
        "beats estimates"
    ),
    (
        r"\bmissed estimates\b",
        "beat estimates"
    ),

    (
        r"\bbeats expectations\b",
        "misses expectations"
    ),
    (
        r"\bbeat expectations\b",
        "miss expectations"
    ),
    (
        r"\bmisses expectations\b",
        "beats expectations"
    ),
    (
        r"\bmissed expectations\b",
        "beat expectations"
    ),

    # Guidance
    (
        r"\braises guidance\b",
        "cuts guidance"
    ),
    (
        r"\braised guidance\b",
        "cut guidance"
    ),
    (
        r"\bcuts guidance\b",
        "raises guidance"
    ),
    (
        r"\bcut guidance\b",
        "raised guidance"
    ),

    # Analyst actions
    (
        r"\bupgraded\b",
        "downgraded"
    ),
    (
        r"\bupgrade\b",
        "downgrade"
    ),
    (
        r"\bdowngraded\b",
        "upgraded"
    ),
    (
        r"\bdowngrade\b",
        "upgrade"
    ),

    # Explicit share/stock movement
    (
        r"\b(stock|shares?) rises\b",
        r"\1 falls"
    ),
    (
        r"\b(stock|shares?) rose\b",
        r"\1 fell"
    ),
    (
        r"\b(stock|shares?) falls\b",
        r"\1 rises"
    ),
    (
        r"\b(stock|shares?) fell\b",
        r"\1 rose"
    ),

    (
        r"\b(stock|shares?) jumps\b",
        r"\1 drops"
    ),
    (
        r"\b(stock|shares?) jumped\b",
        r"\1 dropped"
    ),
    (
        r"\b(stock|shares?) drops\b",
        r"\1 jumps"
    ),
    (
        r"\b(stock|shares?) dropped\b",
        r"\1 jumped"
    ),

    (
        r"\b(stock|shares?) surges\b",
        r"\1 plunges"
    ),
    (
        r"\b(stock|shares?) surged\b",
        r"\1 plunged"
    ),
    (
        r"\b(stock|shares?) plunges\b",
        r"\1 surges"
    ),
    (
        r"\b(stock|shares?) plunged\b",
        r"\1 surged"
    )
]


def strict_sentiment_flip(
    headline
):

    headline = str(headline)

    lower = headline.lower()

    # Avoid contradictions such as:
    # "falls toward another record high"
    contradiction_terms = [
        "record high",
        "record low"
    ]

    for pattern, replacement in (
        STRICT_SENTIMENT_PATTERNS
    ):

        match = re.search(
            pattern,
            headline,
            flags=re.IGNORECASE
        )

        if not match:
            continue

        # Conservative rejection
        if (
            "record high" in lower
            or
            "record low" in lower
        ):
            continue

        changed = re.sub(
            pattern,
            replacement,
            headline,
            count=1,
            flags=re.IGNORECASE
        )

        if changed != headline:

            return changed

    return None


df[
    "sentiment_flip_strict"
] = (
    df[
        "original_headline"
    ]
    .apply(
        strict_sentiment_flip
    )
)


df[
    "sentiment_valid_strict"
] = (
    df[
        "sentiment_flip_strict"
    ].notna()
)


# =========================================================
# 3. STRICT FINANCIAL NUMERIC FILTER
# =========================================================

FINANCIAL_NUMBER_CONTEXT = [

    "revenue",
    "revenues",

    "sales",

    "earnings",
    "eps",

    "profit",
    "profits",

    "loss",
    "losses",

    "income",

    "cash flow",

    "guidance",

    "forecast",

    "price target",

    "valuation",

    "valued at",

    "market cap",
    "market value",

    "acquisition",
    "acquire",
    "buyout",
    "deal",

    "stake",

    "dividend",

    "debt",

    "margin",
    "margins",

    "quarter",
    "quarterly",

    "year-over-year",
    "year over year",

    "growth rate",

    "operating income"
]


def numeric_is_valid(row):

    if pd.isna(
        row[
            "numeric_change_headline"
        ]
    ):
        return False

    headline = str(
        row[
            "original_headline"
        ]
    ).lower()

    return any(
        term in headline
        for term in FINANCIAL_NUMBER_CONTEXT
    )


df[
    "numeric_valid_strict"
] = (
    df.apply(
        numeric_is_valid,
        axis=1
    )
)


# =========================================================
# STRICT OUTPUT COLUMNS
# =========================================================

df[
    "entity_swap_strict"
] = df[
    "entity_swap_headline"
].where(
    df[
        "entity_valid_strict"
    ]
)


df[
    "numeric_change_strict"
] = df[
    "numeric_change_headline"
].where(
    df[
        "numeric_valid_strict"
    ]
)


# =========================================================
# COVERAGE
# =========================================================

entity_count = int(
    df[
        "entity_valid_strict"
    ].sum()
)

sentiment_count = int(
    df[
        "sentiment_valid_strict"
    ].sum()
)

numeric_count = int(
    df[
        "numeric_valid_strict"
    ].sum()
)


print("\n================================")
print("STRICT COVERAGE")
print("================================")

print(
    "Entity:",
    entity_count,
    "/",
    len(df)
)

print(
    "Sentiment:",
    sentiment_count,
    "/",
    len(df)
)

print(
    "Numeric:",
    numeric_count,
    "/",
    len(df)
)


# =========================================================
# EXAMPLE PRINTER
# =========================================================

def examples(
    column,
    title,
    n=10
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

        print("\nORIGINAL:")
        print(
            row[
                "original_headline"
            ]
        )

        print("PERTURBED:")
        print(
            row[column]
        )


examples(
    "entity_swap_strict",
    "STRICT ENTITY EXAMPLES"
)

examples(
    "sentiment_flip_strict",
    "STRICT SENTIMENT EXAMPLES"
)

examples(
    "numeric_change_strict",
    "STRICT NUMERIC EXAMPLES"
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