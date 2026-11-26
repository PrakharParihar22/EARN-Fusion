from pathlib import Path
import re
import difflib

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from sentence_transformers import (
    SentenceTransformer
)


# =========================================================
# SETTINGS
# =========================================================

INPUT_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_verified.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "matched_paraphrase_controls.csv"
)

PARAPHRASE_MODEL = (
    "google/flan-t5-base"
)

SIMILARITY_MODEL = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)

SIMILARITY_THRESHOLD = 0.86

NUM_CANDIDATES = 4


# =========================================================
# COMPANY ALIASES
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


def extract_numbers(text):

    # Extract factual numeric values:
    # 10.1, 23%, $500, 2023, etc.

    values = re.findall(
        r"\d+(?:\.\d+)?",
        str(text)
    )

    return sorted(values)


def target_aliases_present(
    text,
    symbol
):

    found = []

    for alias in ALIASES[
        symbol
    ]:

        if re.search(
            r"\b"
            +
            re.escape(alias)
            +
            r"\b",
            str(text),
            flags=re.IGNORECASE
        ):

            found.append(
                alias.lower()
            )

    return found


def ticker_tokens(text):

    # Parenthesized ticker symbols
    # + explicit uppercase ticker-like tokens.

    tokens = re.findall(
        r"\(([A-Z]{1,5})\)"
        r"|\b([A-Z]{2,5})\b",
        str(text)
    )

    flat = []

    for a, b in tokens:

        token = (
            a
            if a
            else b
        )

        if token:
            flat.append(
                token
            )

    return sorted(
        set(flat)
    )


NEGATIONS = [
    "not",
    "no",
    "never",
    "without"
]


def negation_signature(text):

    words = normalize(
        text
    ).split()

    return sorted([

        word

        for word in words

        if word in NEGATIONS
    ])


def lexical_ratio(
    original,
    candidate
):

    return difflib.SequenceMatcher(
        None,
        normalize(original),
        normalize(candidate)
    ).ratio()


# =========================================================
# HARD FACT-PRESERVATION CHECK
# =========================================================

def preserves_facts(
    original,
    candidate,
    symbol
):

    if normalize(
        original
    ) == normalize(
        candidate
    ):

        return False


    # -----------------------------------------
    # NUMBERS MUST REMAIN IDENTICAL
    # -----------------------------------------

    if (
        extract_numbers(
            original
        )
        !=
        extract_numbers(
            candidate
        )
    ):

        return False


    # -----------------------------------------
    # TARGET ENTITY ALIASES
    # -----------------------------------------

    original_aliases = (
        target_aliases_present(
            original,
            symbol
        )
    )


    candidate_aliases = (
        target_aliases_present(
            candidate,
            symbol
        )
    )


    for alias in original_aliases:

        if alias not in (
            candidate_aliases
        ):

            return False


    # -----------------------------------------
    # TICKER PRESERVATION
    # -----------------------------------------

    if (
        ticker_tokens(
            original
        )
        !=
        ticker_tokens(
            candidate
        )
    ):

        return False


    # -----------------------------------------
    # NEGATION PRESERVATION
    # -----------------------------------------

    if (
        negation_signature(
            original
        )
        !=
        negation_signature(
            candidate
        )
    ):

        return False


    # -----------------------------------------
    # LENGTH SANITY
    # -----------------------------------------

    original_length = len(
        original.split()
    )

    candidate_length = len(
        candidate.split()
    )


    ratio = (
        candidate_length
        /
        max(
            original_length,
            1
        )
    )


    if (
        ratio < 0.65
        or
        ratio > 1.50
    ):

        return False


    # -----------------------------------------
    # REQUIRE SOME REAL WORDING CHANGE
    # -----------------------------------------

    similarity = lexical_ratio(
        original,
        candidate
    )


    if similarity > 0.97:

        return False


    return True


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(
    INPUT_FILE
)


# =========================================================
# ROWS REQUIRING MATCHED PARAPHRASES
# =========================================================

matched_mask = (

    df[
        "entity_final_use"
    ].fillna(False).astype(bool)

    |

    df[
        "sentiment_final_use"
    ].fillna(False).astype(bool)

    |

    df[
        "numeric_final_use"
    ].fillna(False).astype(bool)
)


matched = df[
    matched_mask
].copy()


print("\n================================")
print("MATCHED PARAPHRASE COHORT")
print("================================")

print(
    "Rows:",
    len(matched)
)

print(
    "Unique originals:",
    matched[
        "original_headline"
    ].nunique()
)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)


print(
    "Device:",
    device
)


# =========================================================
# LOAD PARAPHRASER
# =========================================================

print(
    "\nLoading paraphrase model..."
)


tokenizer = (
    AutoTokenizer
    .from_pretrained(
        PARAPHRASE_MODEL
    )
)


generator = (
    AutoModelForSeq2SeqLM
    .from_pretrained(
        PARAPHRASE_MODEL
    )
)


generator.to(
    device
)

generator.eval()


# =========================================================
# LOAD SEMANTIC SIMILARITY MODEL
# =========================================================

print(
    "Loading similarity model..."
)


semantic_model = (
    SentenceTransformer(
        SIMILARITY_MODEL,
        device=str(device)
    )
)


# =========================================================
# UNIQUE ORIGINALS
# =========================================================

unique_rows = (

    matched[
        [
            "original_headline",
            "symbol"
        ]
    ]

    .drop_duplicates(
        subset=[
            "original_headline",
            "symbol"
        ]
    )

    .reset_index(drop=True)
)


results = []


# =========================================================
# GENERATE
# =========================================================

for idx, row in (
    unique_rows.iterrows()
):

    original = str(
        row[
            "original_headline"
        ]
    )

    symbol = row[
        "symbol"
    ]


    prompt = (

        "Paraphrase this financial news headline. "
        "Preserve exactly the same factual meaning, "
        "company names, ticker symbols, numerical values, "
        "dates, direction, sentiment, and event meaning. "
        "Do not add or remove facts. "
        "Change only the wording and sentence structure. "
        "Return only the paraphrased headline.\n\n"

        f"Headline: {original}"
    )


    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )


    inputs = {

        key:
            value.to(device)

        for key, value
        in inputs.items()
    }


    with torch.no_grad():

        generated = (
            generator.generate(

                **inputs,

                max_new_tokens=96,

                num_beams=8,

                num_return_sequences=
                    NUM_CANDIDATES,

                early_stopping=True,

                no_repeat_ngram_size=3
            )
        )


    candidates = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True
    )


    # Remove duplicates
    candidates = list(
        dict.fromkeys(
            candidates
        )
    )


    # =====================================================
    # HARD FILTER
    # =====================================================

    valid_candidates = []


    for candidate in candidates:

        candidate = (
            candidate
            .strip()
            .strip('"')
        )


        if preserves_facts(
            original,
            candidate,
            symbol
        ):

            valid_candidates.append(
                candidate
            )


    # =====================================================
    # SEMANTIC SIMILARITY
    # =====================================================

    best_candidate = None
    best_similarity = np.nan
    best_edit_ratio = np.nan


    if valid_candidates:

        texts = [
            original
        ] + valid_candidates


        vectors = (
            semantic_model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
        )


        original_vector = (
            vectors[0]
        )


        candidate_vectors = (
            vectors[1:]
        )


        similarities = (
            candidate_vectors
            @
            original_vector
        )


        # -----------------------------------------
        # Select highest-semantic-similarity
        # candidate that clears threshold.
        # -----------------------------------------

        order = np.argsort(
            similarities
        )[::-1]


        for candidate_idx in order:

            score = float(
                similarities[
                    candidate_idx
                ]
            )


            candidate = (
                valid_candidates[
                    candidate_idx
                ]
            )


            if (
                score
                >=
                SIMILARITY_THRESHOLD
            ):

                best_candidate = (
                    candidate
                )

                best_similarity = (
                    score
                )

                best_edit_ratio = (
                    lexical_ratio(
                        original,
                        candidate
                    )
                )

                break


    results.append({

        "original_headline":
            original,

        "symbol":
            symbol,

        "paraphrase_headline":
            best_candidate,

        "paraphrase_similarity":
            best_similarity,

        "paraphrase_lexical_ratio":
            best_edit_ratio,

        "candidate_count":
            len(candidates),

        "hard_valid_candidates":
            len(
                valid_candidates
            ),

        "paraphrase_valid":
            best_candidate
            is not None
    })


    if (
        (idx + 1) % 25
        == 0
    ):

        print(
            f"{idx+1}/"
            f"{len(unique_rows)}"
        )


# =========================================================
# PARAPHRASE LOOKUP
# =========================================================

paraphrase_df = pd.DataFrame(
    results
)


matched = matched.merge(

    paraphrase_df,

    on=[
        "original_headline",
        "symbol"
    ],

    how="left"
)


# =========================================================
# COVERAGE
# =========================================================

valid_count = int(

    matched[
        "paraphrase_valid"
    ]
    .fillna(False)
    .sum()
)


print("\n================================")
print("PARAPHRASE COVERAGE")
print("================================")

print(
    "Matched rows:",
    len(matched)
)

print(
    "Valid paraphrases:",
    valid_count
)

print(
    "Coverage:",
    round(
        valid_count
        /
        len(matched),
        4
    )
)


# =========================================================
# CHECK FACT PRESERVATION AGAIN
# =========================================================

fact_failures = 0


for _, row in matched[
    matched[
        "paraphrase_valid"
    ].fillna(False)
].iterrows():

    if not preserves_facts(

        row[
            "original_headline"
        ],

        row[
            "paraphrase_headline"
        ],

        row[
            "symbol"
        ]
    ):

        fact_failures += 1


print(
    "Fact-check failures:",
    fact_failures
)


# =========================================================
# EXAMPLES
# =========================================================

print("\n================================")
print("PARAPHRASE EXAMPLES")
print("================================")


valid_examples = matched[
    matched[
        "paraphrase_valid"
    ].fillna(False)
].drop_duplicates(
    subset=[
        "original_headline",
        "symbol"
    ]
)


for _, row in (
    valid_examples
    .head(20)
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

    print("PARAPHRASE:")

    print(
        row[
            "paraphrase_headline"
        ]
    )

    print(
        "Semantic similarity:",
        round(
            row[
                "paraphrase_similarity"
            ],
            4
        )
    )

    print(
        "Lexical ratio:",
        round(
            row[
                "paraphrase_lexical_ratio"
            ],
            4
        )
    )


# =========================================================
# SAVE
# =========================================================

matched.to_csv(
    OUTPUT_FILE,
    index=False
)


paraphrase_df.to_csv(
    "semantic_audit/"
    "paraphrase_generation_log.csv",
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print(
    "semantic_audit/"
    "paraphrase_generation_log.csv"
)

print("\nStep 28 complete.")