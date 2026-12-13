from pathlib import Path
import pandas as pd


INPUT_FILE = Path(
    "semantic_audit/"
    "verified_paraphrase_subset.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "manual_paraphrase_review.csv"
)


df = pd.read_csv(INPUT_FILE)


# =========================================================
# KEEP ONLY COLUMNS NEEDED FOR REVIEW
# =========================================================

review = df[
    [
        "row_id",
        "fold",
        "symbol",
        "date",

        "original_headline",
        "paraphrase_final",

        "paraphrase_similarity",
        "paraphrase_lexical_ratio",

        "nli_original_to_paraphrase",
        "nli_paraphrase_to_original",
        "nli_min_entailment",

        "entity_final_use",
        "sentiment_final_use",
        "numeric_final_use"
    ]
].copy()


# =========================================================
# HUMAN REVIEW FIELDS
# =========================================================

review["manual_accept"] = ""

review["manual_reason"] = ""

review["review_notes"] = ""


# =========================================================
# SORT LOWEST-CONFIDENCE FIRST
# =========================================================

review = review.sort_values(
    [
        "nli_min_entailment",
        "paraphrase_similarity"
    ],
    ascending=True
)


review.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n================================")
print("MANUAL PARAPHRASE REVIEW")
print("================================")

print("Rows to review:", len(review))

print("\nFactor coverage before manual review:")

print(
    "Entity:",
    int(
        review[
            "entity_final_use"
        ].fillna(False).sum()
    )
)

print(
    "Sentiment:",
    int(
        review[
            "sentiment_final_use"
        ].fillna(False).sum()
    )
)

print(
    "Numeric:",
    int(
        review[
            "numeric_final_use"
        ].fillna(False).sum()
    )
)

print("\nSaved:")
print(OUTPUT_FILE)