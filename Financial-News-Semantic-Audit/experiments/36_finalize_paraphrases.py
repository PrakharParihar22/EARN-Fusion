from pathlib import Path
import pandas as pd


INPUT_FILE = Path(
    "semantic_audit/"
    "manual_paraphrase_review.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "final_paraphrase_controls.csv"
)


df = pd.read_csv(INPUT_FILE)


# =========================================================
# VALIDATE REVIEW
# =========================================================

valid_values = {0, 1}

reviewed = df[
    "manual_accept"
].dropna()


bad_values = set(
    reviewed.unique()
) - valid_values


if bad_values:

    raise RuntimeError(
        f"Unexpected manual_accept values: "
        f"{bad_values}"
    )


missing = df[
    "manual_accept"
].isna().sum()


if missing > 0:

    raise RuntimeError(
        f"{missing} rows still need review."
    )


# =========================================================
# ACCEPTED PARAPHRASES
# =========================================================

final = df[
    df[
        "manual_accept"
    ] == 1
].copy()


print("\n================================")
print("FINAL PARAPHRASE SET")
print("================================")

print(
    "Reviewed:",
    len(df)
)

print(
    "Accepted:",
    len(final)
)

print(
    "Rejected:",
    len(df) - len(final)
)

print(
    "Acceptance rate:",
    round(
        len(final) / len(df),
        4
    )
)


# =========================================================
# MATCHED FACTOR COVERAGE
# =========================================================

print("\n================================")
print("MATCHED FACTOR COVERAGE")
print("================================")


for column, label in [

    (
        "entity_final_use",
        "Entity"
    ),

    (
        "sentiment_final_use",
        "Sentiment"
    ),

    (
        "numeric_final_use",
        "Numeric"
    )
]:

    count = int(
        final[
            column
        ].fillna(False).sum()
    )

    print(
        f"{label}:",
        count
    )


# =========================================================
# REJECTION REASONS
# =========================================================

rejected = df[
    df[
        "manual_accept"
    ] == 0
]


print("\n================================")
print("REJECTION REASONS")
print("================================")

print(
    rejected[
        "manual_reason"
    ]
    .value_counts(
        dropna=False
    )
)


# =========================================================
# SAVE
# =========================================================

final.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nParaphrase controls frozen.")