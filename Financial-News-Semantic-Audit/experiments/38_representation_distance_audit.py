from pathlib import Path
import re
import difflib

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
N_BOOTSTRAPS = 5000

rng = np.random.default_rng(SEED)


# =========================================================
# FILES
# =========================================================

MASTER_FILE = Path(
    "data/processed/"
    "all_stocks_with_split_clean_indexed.csv"
)

TEXT_FILE = Path(
    "data/processed/"
    "all_stocks_finbert_embeddings_clean.npz"
)

AUDIT_FILE = Path(
    "semantic_audit/"
    "structural_audit_controls_strict.csv"
)

SEMANTIC_FILE = Path(
    "semantic_audit/"
    "controlled_semantic_perturbations_verified.csv"
)

PARAPHRASE_FILE = Path(
    "semantic_audit/"
    "final_paraphrase_controls.csv"
)

CACHE_FILE = Path(
    "semantic_audit/"
    "step29_counterfactual_finbert_cache.npz"
)

MATCHED_FILE = Path(
    "semantic_audit/"
    "matched_entity_paraphrase_shuffled.csv"
)

OUTPUT_ROWS = Path(
    "semantic_audit/"
    "representation_distance_rows.csv"
)

OUTPUT_SUMMARY = Path(
    "semantic_audit/"
    "representation_distance_summary.csv"
)

OUTPUT_CONTRASTS = Path(
    "semantic_audit/"
    "representation_distance_contrasts.csv"
)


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


def lexical_distance(a, b):

    similarity = difflib.SequenceMatcher(
        None,
        normalize(a),
        normalize(b)
    ).ratio()

    return 1.0 - similarity


def cosine_distance(a, b):

    denominator = (
        np.linalg.norm(a)
        *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return np.nan

    similarity = (
        np.dot(a, b)
        /
        denominator
    )

    return 1.0 - similarity


def standardized_rms_distance(
    scaler,
    a,
    b
):

    a_scaled = scaler.transform(
        a.reshape(1, -1)
    )[0]

    b_scaled = scaler.transform(
        b.reshape(1, -1)
    )[0]

    difference = (
        a_scaled
        -
        b_scaled
    )

    return np.sqrt(
        np.mean(
            difference ** 2
        )
    )


def as_bool(series):

    if series.dtype == bool:
        return series

    return (
        series
        .astype(str)
        .str.lower()
        .isin(
            ["true", "1", "yes"]
        )
    )


# =========================================================
# LOAD
# =========================================================

master = pd.read_csv(
    MASTER_FILE
)

audit = pd.read_csv(
    AUDIT_FILE
)

semantic = pd.read_csv(
    SEMANTIC_FILE
)

paraphrase = pd.read_csv(
    PARAPHRASE_FILE
)

matched_results = pd.read_csv(
    MATCHED_FILE
)


master["date"] = pd.to_datetime(
    master["date"]
)

audit["date"] = pd.to_datetime(
    audit["date"]
)

audit[
    "shuffled_source_date"
] = pd.to_datetime(
    audit[
        "shuffled_source_date"
    ]
)


text_npz = np.load(
    TEXT_FILE
)

X_text = text_npz[
    "X_text"
]

row_ids = text_npz[
    "row_ids"
]


assert np.array_equal(
    row_ids,
    master[
        "row_id"
    ].values
)


cache = np.load(
    CACHE_FILE,
    allow_pickle=True
)


cached_texts = cache[
    "texts"
].tolist()

cached_embeddings = cache[
    "embeddings"
]


embedding_lookup = {

    text:
        cached_embeddings[i]

    for i, text in enumerate(
        cached_texts
    )
}


# =========================================================
# ENTITY SET
# =========================================================

semantic[
    "entity_final_use"
] = as_bool(
    semantic[
        "entity_final_use"
    ]
)


entity = semantic[
    semantic[
        "entity_final_use"
    ]
].copy()


# =========================================================
# MATCHED 78 IDS
# =========================================================

matched_ids = set(
    paraphrase[
        "row_id"
    ].astype(int)
)


entity = entity[
    entity[
        "row_id"
    ].astype(int)
    .isin(
        matched_ids
    )
].copy()


assert len(entity) == 78
assert len(paraphrase) == 78


print("\n================================")
print("MATCHED COHORT")
print("================================")

print(
    "Rows:",
    len(matched_ids)
)


# =========================================================
# MASTER SOURCE LOOKUP
# =========================================================

row_lookup = {

    (
        row[
            "symbol"
        ],
        row[
            "date"
        ]
    ):
        int(
            row[
                "row_id"
            ]
        )

    for _, row
    in master.iterrows()
}


# =========================================================
# BUILD FOLD-SPECIFIC SCALERS
# =========================================================

fold_scalers = {}


for fold in sorted(
    audit[
        "fold"
    ].unique()
):

    fold = int(fold)


    fold_test = audit[
        audit[
            "fold"
        ]
        ==
        fold
    ]


    test_start = (
        fold_test[
            "date"
        ].min()
    )


    train_ids = (

        master[
            master[
                "date"
            ]
            <
            test_start
        ][
            "row_id"
        ]

        .values
        .astype(int)
    )


    scaler = StandardScaler()


    scaler.fit(
        X_text[
            train_ids
        ]
    )


    fold_scalers[
        fold
    ] = scaler


# =========================================================
# LOOKUPS
# =========================================================

audit_lookup = (
    audit
    .set_index(
        "row_id"
    )
)

entity_lookup = (
    entity
    .set_index(
        "row_id"
    )
)

paraphrase_lookup = (
    paraphrase
    .set_index(
        "row_id"
    )
)

matched_lookup = (
    matched_results
    .set_index(
        "row_id"
    )
)


# =========================================================
# BUILD ROWS
# =========================================================

records = []


for row_id in sorted(
    matched_ids
):

    row_id = int(row_id)


    audit_row = (
        audit_lookup.loc[
            row_id
        ]
    )

    entity_row = (
        entity_lookup.loc[
            row_id
        ]
    )

    para_row = (
        paraphrase_lookup.loc[
            row_id
        ]
    )

    result_row = (
        matched_lookup.loc[
            row_id
        ]
    )


    fold = int(
        audit_row[
            "fold"
        ]
    )


    scaler = fold_scalers[
        fold
    ]


    original_text = str(
        audit_row[
            "original_headline"
        ]
    )


    original_embedding = (
        X_text[
            row_id
        ]
    )


    # -----------------------------------------------------
    # ENTITY
    # -----------------------------------------------------

    entity_text = str(
        entity_row[
            "entity_swap_verified"
        ]
    )


    entity_embedding = (
        embedding_lookup[
            entity_text
        ]
    )


    # -----------------------------------------------------
    # PARAPHRASE
    # -----------------------------------------------------

    para_text = str(
        para_row[
            "paraphrase_final"
        ]
    )


    para_embedding = (
        embedding_lookup[
            para_text
        ]
    )


    # -----------------------------------------------------
    # SHUFFLED SOURCE
    # -----------------------------------------------------

    shuffle_key = (

        audit_row[
            "shuffled_source_symbol"
        ],

        audit_row[
            "shuffled_source_date"
        ]
    )


    shuffled_row_id = (
        row_lookup[
            shuffle_key
        ]
    )


    shuffled_embedding = (
        X_text[
            shuffled_row_id
        ]
    )


    shuffled_text = str(
        audit_row[
            "shuffled_headline"
        ]
    )


    conditions = [

        (
            "Entity",
            entity_text,
            entity_embedding,
            result_row[
                "entity_abs_delta"
            ]
        ),

        (
            "Paraphrase",
            para_text,
            para_embedding,
            result_row[
                "paraphrase_abs_delta"
            ]
        ),

        (
            "Shuffled",
            shuffled_text,
            shuffled_embedding,
            result_row[
                "shuffled_abs_delta"
            ]
        )
    ]


    for (
        condition,
        changed_text,
        changed_embedding,
        output_abs_delta
    ) in conditions:


        records.append({

            "row_id":
                row_id,

            "fold":
                fold,

            "symbol":
                audit_row[
                    "symbol"
                ],

            "date":
                audit_row[
                    "date"
                ],

            "condition":
                condition,

            "output_abs_delta":
                float(
                    output_abs_delta
                ),

            "lexical_distance":
                lexical_distance(
                    original_text,
                    changed_text
                ),

            "finbert_cosine_distance":
                cosine_distance(
                    original_embedding,
                    changed_embedding
                ),

            "standardized_rms_distance":
                standardized_rms_distance(
                    scaler,
                    original_embedding,
                    changed_embedding
                )
        })


distance_df = pd.DataFrame(
    records
)


# =========================================================
# SUMMARY
# =========================================================

summary = (

    distance_df

    .groupby(
        "condition"
    )

    .agg(

        n=(
            "row_id",
            "size"
        ),

        mean_abs_delta=(
            "output_abs_delta",
            "mean"
        ),

        mean_lexical_distance=(
            "lexical_distance",
            "mean"
        ),

        median_lexical_distance=(
            "lexical_distance",
            "median"
        ),

        mean_finbert_cosine_distance=(
            "finbert_cosine_distance",
            "mean"
        ),

        median_finbert_cosine_distance=(
            "finbert_cosine_distance",
            "median"
        ),

        mean_standardized_rms_distance=(
            "standardized_rms_distance",
            "mean"
        ),

        median_standardized_rms_distance=(
            "standardized_rms_distance",
            "median"
        )
    )

    .reset_index()
)


print("\n================================")
print("REPRESENTATION DISTANCE SUMMARY")
print("================================")

print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# PAIRED PIVOT
# =========================================================

metrics = [

    "lexical_distance",
    "finbert_cosine_distance",
    "standardized_rms_distance"
]


# =========================================================
# DATE-CLUSTER BOOTSTRAP
# =========================================================

def paired_bootstrap(
    paired,
    a,
    b
):

    paired = paired.copy()


    paired[
        "difference"
    ] = (
        paired[a]
        -
        paired[b]
    )


    observed = (
        paired[
            "difference"
        ].mean()
    )


    dates = np.array(
        sorted(
            paired[
                "date"
            ].unique()
        )
    )


    grouped = (

        paired

        .groupby(
            "date"
        )

        .agg(

            difference_sum=(
                "difference",
                "sum"
            ),

            n=(
                "difference",
                "size"
            )
        )

        .reindex(
            dates
        )
    )


    sums = grouped[
        "difference_sum"
    ].values

    counts = grouped[
        "n"
    ].values


    boot = []


    for _ in range(
        N_BOOTSTRAPS
    ):

        sampled = rng.integers(
            0,
            len(dates),
            len(dates)
        )


        value = (

            sums[
                sampled
            ].sum()

            /

            counts[
                sampled
            ].sum()
        )


        boot.append(
            value
        )


    boot = np.array(
        boot
    )


    lower = np.percentile(
        boot,
        2.5
    )

    upper = np.percentile(
        boot,
        97.5
    )


    p_lower = np.mean(
        boot <= 0
    )

    p_upper = np.mean(
        boot >= 0
    )


    p_value = min(
        1.0,
        2
        *
        min(
            p_lower,
            p_upper
        )
    )


    return {

        "difference":
            observed,

        "ci_lower":
            lower,

        "ci_upper":
            upper,

        "bootstrap_p":
            p_value
    }


contrast_rows = []


for metric in metrics:

    pivot = (

        distance_df

        .pivot(
            index=[
                "row_id",
                "date"
            ],
            columns=
                "condition",
            values=
                metric
        )

        .reset_index()
    )


    for a, b in [

        (
            "Entity",
            "Paraphrase"
        ),

        (
            "Shuffled",
            "Paraphrase"
        ),

        (
            "Entity",
            "Shuffled"
        )
    ]:


        result = paired_bootstrap(
            pivot,
            a,
            b
        )


        contrast_rows.append({

            "metric":
                metric,

            "contrast":
                f"{a}_vs_{b}",

            **result
        })


contrasts = pd.DataFrame(
    contrast_rows
)


print("\n================================")
print("DISTANCE CONTRASTS")
print("================================")

print(
    contrasts.to_string(
        index=False
    )
)


# =========================================================
# CORRELATION WITH OUTPUT CHANGE
# =========================================================

print("\n================================")
print("DISTANCE vs OUTPUT SENSITIVITY")
print("================================")


correlation_rows = []


for condition in [

    "Entity",
    "Paraphrase",
    "Shuffled"

]:

    subset = distance_df[
        distance_df[
            "condition"
        ]
        ==
        condition
    ]


    for metric in metrics:

        corr = (

            subset[
                [
                    metric,
                    "output_abs_delta"
                ]
            ]

            .corr(
                method="spearman"
            )

            .iloc[
                0,
                1
            ]
        )


        correlation_rows.append({

            "condition":
                condition,

            "distance_metric":
                metric,

            "spearman_r":
                corr
        })


correlations = pd.DataFrame(
    correlation_rows
)


print(
    correlations.to_string(
        index=False
    )
)


# =========================================================
# SAVE
# =========================================================

distance_df.to_csv(
    OUTPUT_ROWS,
    index=False
)

summary.to_csv(
    OUTPUT_SUMMARY,
    index=False
)

contrasts.to_csv(
    OUTPUT_CONTRASTS,
    index=False
)

correlations.to_csv(
    "semantic_audit/"
    "representation_distance_correlations.csv",
    index=False
)


print("\nSaved:")
print(OUTPUT_ROWS)
print(OUTPUT_SUMMARY)
print(OUTPUT_CONTRASTS)

print(
    "semantic_audit/"
    "representation_distance_correlations.csv"
)

print("\nStep 30 complete.")