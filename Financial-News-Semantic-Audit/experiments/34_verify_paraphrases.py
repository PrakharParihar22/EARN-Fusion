from pathlib import Path
import re
import difflib

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# =========================================================
# SETTINGS
# =========================================================

INPUT_FILE = Path(
    "semantic_audit/"
    "matched_paraphrase_controls.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "matched_paraphrase_controls_verified.csv"
)

NLI_MODEL = (
    "cross-encoder/"
    "nli-deberta-v3-base"
)

# Both directions must entail one another.
NLI_THRESHOLD = 0.75

# Already generated similarity score.
SEMANTIC_SIM_THRESHOLD = 0.90

# Reject almost-identical punctuation-only edits.
MAX_LEXICAL_RATIO = 0.94

BATCH_SIZE = 16


# =========================================================
# TARGET ALIASES
# =========================================================

ALIASES = {

    "AAPL": ["Apple", "AAPL"],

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
# NUMBER WORDS
# =========================================================

NUMBER_WORDS = [

    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten"
]


# =========================================================
# SENTIMENT / DIRECTION GROUPS
# =========================================================

POSITIVE_TERMS = [

    "rise",
    "rises",
    "rose",
    "rising",

    "jump",
    "jumps",
    "jumped",

    "surge",
    "surges",
    "surged",

    "soar",
    "soars",
    "soared",

    "gain",
    "gains",
    "gained",

    "higher",
    "up",

    "beat",
    "beats",
    "beating",

    "upgrade",
    "upgraded",

    "bull",
    "bullish",

    "growth"
]


NEGATIVE_TERMS = [

    "fall",
    "falls",
    "fell",
    "falling",

    "drop",
    "drops",
    "dropped",

    "plunge",
    "plunges",
    "plunged",

    "decline",
    "declines",
    "declined",

    "lower",
    "down",

    "miss",
    "misses",
    "missed",

    "downgrade",
    "downgraded",

    "bear",
    "bearish",

    "loss",
    "losses"
]


# =========================================================
# HELPERS
# =========================================================

def normalize(text):

    text = str(text).lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def lexical_ratio(a, b):

    return difflib.SequenceMatcher(
        None,
        normalize(a),
        normalize(b)
    ).ratio()


def extract_numeric_values(text):

    return sorted(
        re.findall(
            r"\d+(?:\.\d+)?",
            str(text)
        )
    )


def extract_number_words(text):

    text = normalize(text)

    found = []

    for word in NUMBER_WORDS:

        count = len(
            re.findall(
                rf"\b{word}\b",
                text
            )
        )

        found.extend(
            [word] * count
        )

    return sorted(found)


def target_alias_present(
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


def contains_term(
    text,
    terms
):

    text = normalize(text)

    for term in terms:

        if re.search(
            r"\b"
            +
            re.escape(term)
            +
            r"\b",
            text
        ):

            return True

    return False


def direction_signature(text):

    return (

        contains_term(
            text,
            POSITIVE_TERMS
        ),

        contains_term(
            text,
            NEGATIVE_TERMS
        )
    )


def question_status(text):

    text = str(text).strip()

    return text.endswith("?")


# =========================================================
# BASIC HARD FILTER
# =========================================================

def hard_validation(row):

    original = str(
        row[
            "original_headline"
        ]
    )

    candidate = row[
        "paraphrase_headline"
    ]

    symbol = row["symbol"]


    if pd.isna(candidate):
        return False, "missing"


    candidate = str(candidate)


    # -----------------------------------------
    # Must actually be different
    # -----------------------------------------

    if normalize(original) == normalize(
        candidate
    ):

        return False, "identical"


    # -----------------------------------------
    # Preserve question vs statement
    # -----------------------------------------

    if (
        question_status(original)
        !=
        question_status(candidate)
    ):

        return False, "question_changed"


    # -----------------------------------------
    # Preserve numeric digits
    # -----------------------------------------

    if (
        extract_numeric_values(
            original
        )
        !=
        extract_numeric_values(
            candidate
        )
    ):

        return False, "numbers_changed"


    # -----------------------------------------
    # Preserve number words
    # -----------------------------------------

    if (
        extract_number_words(
            original
        )
        !=
        extract_number_words(
            candidate
        )
    ):

        return False, "number_words_changed"


    # -----------------------------------------
    # Preserve target company
    # -----------------------------------------

    if (
        target_alias_present(
            original,
            symbol
        )
        and
        not target_alias_present(
            candidate,
            symbol
        )
    ):

        return False, "target_entity_removed"


    # -----------------------------------------
    # Preserve broad direction
    # -----------------------------------------

    if (
        direction_signature(original)
        !=
        direction_signature(candidate)
    ):

        return False, "direction_changed"


    # -----------------------------------------
    # Sentence-transformer similarity
    # -----------------------------------------

    similarity = row.get(
        "paraphrase_similarity",
        np.nan
    )


    if (
        pd.isna(similarity)
        or
        float(similarity)
        <
        SEMANTIC_SIM_THRESHOLD
    ):

        return False, "low_similarity"


    # -----------------------------------------
    # Require meaningful surface change
    # -----------------------------------------

    ratio = lexical_ratio(
        original,
        candidate
    )


    if ratio > MAX_LEXICAL_RATIO:

        return False, "too_similar"


    return True, "hard_pass"


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(
    INPUT_FILE
)


print("\n================================")
print("INPUT PARAPHRASES")
print("================================")

print(
    "Rows:",
    len(df)
)

print(
    "Generated valid:",
    int(
        df[
            "paraphrase_valid"
        ]
        .fillna(False)
        .sum()
    )
)


# =========================================================
# HARD VALIDATION
# =========================================================

hard_results = df.apply(
    hard_validation,
    axis=1
)


df[
    "hard_valid"
] = [

    result[0]

    for result in hard_results
]


df[
    "hard_reason"
] = [

    result[1]

    for result in hard_results
]


hard_df = df[
    df[
        "hard_valid"
    ]
].copy()


print("\n================================")
print("HARD FILTER")
print("================================")

print(
    "Passed:",
    len(hard_df)
)

print("\nRejection reasons:")

print(
    df[
        "hard_reason"
    ].value_counts()
)


# =========================================================
# LOAD NLI MODEL
# =========================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)


print(
    "\nDevice:",
    device
)

print(
    "Loading NLI model..."
)


tokenizer = (
    AutoTokenizer
    .from_pretrained(
        NLI_MODEL
    )
)


model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        NLI_MODEL
    )
)


model.to(device)

model.eval()


print(
    "NLI labels:",
    model.config.id2label
)


# =========================================================
# FIND ENTAILMENT LABEL
# =========================================================

entailment_index = None


for label_id, label_name in (
    model.config.id2label.items()
):

    if "entail" in str(
        label_name
    ).lower():

        entailment_index = int(
            label_id
        )

        break


if entailment_index is None:

    raise RuntimeError(
        "Could not identify entailment "
        "label from model.config.id2label. "
        "Do not guess the label order."
    )


print(
    "Entailment label index:",
    entailment_index
)


# =========================================================
# NLI SCORING
# =========================================================

def nli_scores(
    premises,
    hypotheses
):

    all_scores = []


    for start in range(
        0,
        len(premises),
        BATCH_SIZE
    ):

        p_batch = premises[
            start:
            start + BATCH_SIZE
        ]

        h_batch = hypotheses[
            start:
            start + BATCH_SIZE
        ]


        encoded = tokenizer(

            p_batch,
            h_batch,

            padding=True,
            truncation=True,

            max_length=256,

            return_tensors="pt"
        )


        encoded = {

            key:
                value.to(device)

            for key, value
            in encoded.items()
        }


        with torch.no_grad():

            logits = model(
                **encoded
            ).logits


            probs = torch.softmax(
                logits,
                dim=-1
            )


        entail_probs = (

            probs[
                :,
                entailment_index
            ]

            .detach()

            .cpu()

            .numpy()
        )


        all_scores.extend(
            entail_probs.tolist()
        )


    return np.array(
        all_scores
    )


originals = (
    hard_df[
        "original_headline"
    ]
    .astype(str)
    .tolist()
)


paraphrases = (
    hard_df[
        "paraphrase_headline"
    ]
    .astype(str)
    .tolist()
)


# Original -> paraphrase
forward_scores = nli_scores(
    originals,
    paraphrases
)


# Paraphrase -> original
reverse_scores = nli_scores(
    paraphrases,
    originals
)


hard_df[
    "nli_original_to_paraphrase"
] = forward_scores


hard_df[
    "nli_paraphrase_to_original"
] = reverse_scores


hard_df[
    "nli_min_entailment"
] = np.minimum(
    forward_scores,
    reverse_scores
)


hard_df[
    "paraphrase_verified"
] = (

    hard_df[
        "nli_original_to_paraphrase"
    ]
    >=
    NLI_THRESHOLD

) & (

    hard_df[
        "nli_paraphrase_to_original"
    ]
    >=
    NLI_THRESHOLD
)


# =========================================================
# MERGE SCORES BACK
# =========================================================

for column in [

    "nli_original_to_paraphrase",
    "nli_paraphrase_to_original",
    "nli_min_entailment",
    "paraphrase_verified"

]:

    df[column] = np.nan


df.loc[
    hard_df.index,
    "nli_original_to_paraphrase"
] = hard_df[
    "nli_original_to_paraphrase"
]


df.loc[
    hard_df.index,
    "nli_paraphrase_to_original"
] = hard_df[
    "nli_paraphrase_to_original"
]


df.loc[
    hard_df.index,
    "nli_min_entailment"
] = hard_df[
    "nli_min_entailment"
]


df.loc[
    hard_df.index,
    "paraphrase_verified"
] = hard_df[
    "paraphrase_verified"
]


df[
    "paraphrase_verified"
] = (

    df[
        "paraphrase_verified"
    ]
    .fillna(False)
    .astype(bool)
)


df[
    "paraphrase_final"
] = df[
    "paraphrase_headline"
].where(
    df[
        "paraphrase_verified"
    ]
)


# =========================================================
# RESULTS
# =========================================================

verified = df[
    df[
        "paraphrase_verified"
    ]
].copy()


print("\n================================")
print("FINAL PARAPHRASE VERIFICATION")
print("================================")


print(
    "Matched rows:",
    len(df)
)

print(
    "Generated candidates:",
    int(
        df[
            "paraphrase_valid"
        ]
        .fillna(False)
        .sum()
    )
)

print(
    "Hard-filter passes:",
    int(
        df[
            "hard_valid"
        ].sum()
    )
)

print(
    "NLI verified:",
    len(verified)
)

print(
    "Final coverage:",
    round(
        len(verified)
        /
        len(df),
        4
    )
)


# =========================================================
# SCORE DISTRIBUTION
# =========================================================

if len(verified) > 0:

    print("\n================================")
    print("VERIFIED QUALITY")
    print("================================")

    print(
        verified[
            [
                "paraphrase_similarity",
                "paraphrase_lexical_ratio",
                "nli_original_to_paraphrase",
                "nli_paraphrase_to_original",
                "nli_min_entailment"
            ]
        ].describe()
    )


# =========================================================
# LOWEST-SCORING PASSES
# =========================================================
#
# These are the examples most worth manually reviewing.
# =========================================================

print("\n================================")
print("LOWEST NLI VERIFIED EXAMPLES")
print("================================")


review = (

    verified

    .sort_values(
        "nli_min_entailment"
    )

    .head(20)
)


for _, row in (
    review.iterrows()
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

    print("PARAPHRASE:")

    print(
        row[
            "paraphrase_final"
        ]
    )

    print(
        "NLI forward:",
        round(
            float(
                row[
                    "nli_original_to_paraphrase"
                ]
            ),
            4
        )
    )

    print(
        "NLI reverse:",
        round(
            float(
                row[
                    "nli_paraphrase_to_original"
                ]
            ),
            4
        )
    )

    print(
        "Similarity:",
        round(
            float(
                row[
                    "paraphrase_similarity"
                ]
            ),
            4
        )
    )

    print(
        "Lexical:",
        round(
            lexical_ratio(
                row[
                    "original_headline"
                ],
                row[
                    "paraphrase_final"
                ]
            ),
            4
        )
    )


# =========================================================
# SAVE
# =========================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


verified.to_csv(

    "semantic_audit/"
    "verified_paraphrase_subset.csv",

    index=False
)


print("\nSaved:")

print(
    OUTPUT_FILE
)

print(
    "semantic_audit/"
    "verified_paraphrase_subset.csv"
)

print(
    "\nStep 28B complete."
)