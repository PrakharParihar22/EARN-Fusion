from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModel
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
N_BOOTSTRAPS = 5000
BATCH_SIZE = 32

FINBERT_MODEL = "ProsusAI/finbert"

rng = np.random.default_rng(SEED)


# =========================================================
# FILES
# =========================================================

MASTER_FILE = Path(
    "data/processed/"
    "all_stocks_with_split_clean_indexed.csv"
)

TEXT_EMBEDDINGS_FILE = Path(
    "data/processed/"
    "all_stocks_finbert_embeddings_clean.npz"
)

AUDIT_BASE_FILE = Path(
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

STRUCTURAL_RESULTS_FILE = Path(
    "semantic_audit/"
    "structural_sensitivity_results.csv"
)

ROLLING_RESULTS_FILE = Path(
    "results/"
    "rolling_temporal_backtest.csv"
)

OUTPUT_ROWS = Path(
    "semantic_audit/"
    "matched_semantic_attribution_rows.csv"
)

OUTPUT_SUMMARY = Path(
    "semantic_audit/"
    "matched_semantic_attribution_summary.csv"
)

OUTPUT_CONTRASTS = Path(
    "semantic_audit/"
    "matched_semantic_attribution_contrasts.csv"
)

CACHE_FILE = Path(
    "semantic_audit/"
    "step29_counterfactual_finbert_cache.npz"
)


# =========================================================
# BOOLEAN HELPER
# =========================================================

def as_bool(series):

    if series.dtype == bool:
        return series

    return (
        series
        .astype(str)
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes"
            ]
        )
    )


# =========================================================
# LOAD
# =========================================================

master = pd.read_csv(
    MASTER_FILE
)

audit_base = pd.read_csv(
    AUDIT_BASE_FILE
)

semantic = pd.read_csv(
    SEMANTIC_FILE
)

paraphrase = pd.read_csv(
    PARAPHRASE_FILE
)

structural = pd.read_csv(
    STRUCTURAL_RESULTS_FILE
)

rolling_results = pd.read_csv(
    ROLLING_RESULTS_FILE
)

text_npz = np.load(
    TEXT_EMBEDDINGS_FILE
)


# =========================================================
# DATE TYPES
# =========================================================

for frame in [
    master,
    audit_base,
    semantic,
    paraphrase,
    structural
]:

    if "date" in frame.columns:

        frame["date"] = pd.to_datetime(
            frame["date"]
        )


# =========================================================
# ORIGINAL EMBEDDINGS
# =========================================================

X_text = text_npz[
    "X_text"
]

y = text_npz[
    "y"
]

row_ids = text_npz[
    "row_ids"
]


assert np.array_equal(
    row_ids,
    master["row_id"].values
)


print("\n================================")
print("DATA")
print("================================")

print(
    "Master:",
    len(master)
)

print(
    "Audit cohort:",
    len(audit_base)
)

print(
    "Embeddings:",
    X_text.shape
)

print(
    "Final paraphrases:",
    len(paraphrase)
)


# =========================================================
# FINAL SEMANTIC SETS
# =========================================================

semantic[
    "entity_final_use"
] = as_bool(
    semantic[
        "entity_final_use"
    ]
)

semantic[
    "sentiment_final_use"
] = as_bool(
    semantic[
        "sentiment_final_use"
    ]
)

semantic[
    "numeric_final_use"
] = as_bool(
    semantic[
        "numeric_final_use"
    ]
)


entity_all = semantic[
    semantic[
        "entity_final_use"
    ]
].copy()


sentiment_all = semantic[
    semantic[
        "sentiment_final_use"
    ]
].copy()


numeric_all = semantic[
    semantic[
        "numeric_final_use"
    ]
].copy()


print("\n================================")
print("SEMANTIC SETS")
print("================================")

print(
    "Entity:",
    len(entity_all)
)

print(
    "Sentiment:",
    len(sentiment_all)
)

print(
    "Numeric:",
    len(numeric_all)
)

print(
    "Paraphrase:",
    len(paraphrase)
)


# =========================================================
# VERIFY MATCHED PARAPHRASE / ENTITY SET
# =========================================================

matched_ids = set(
    paraphrase[
        "row_id"
    ].astype(int)
)


entity_ids = set(
    entity_all[
        "row_id"
    ].astype(int)
)


assert matched_ids.issubset(
    entity_ids
)


print(
    "\nMatched entity + paraphrase:",
    len(matched_ids)
)


# =========================================================
# FOLD C VALUES
# =========================================================

fold_c = {}


for fold in sorted(
    audit_base[
        "fold"
    ].unique()
):

    values = (
        rolling_results[
            rolling_results["fold"]
            ==
            fold
        ][
            "text_C"
        ]
        .dropna()
        .unique()
    )


    if len(values) != 1:

        raise RuntimeError(
            f"Fold {fold}: "
            f"unexpected C values "
            f"{values}"
        )


    fold_c[
        int(fold)
    ] = float(
        values[0]
    )


print("\n================================")
print("TEXT C VALUES")
print("================================")

print(fold_c)


# =========================================================
# MODEL
# =========================================================

def make_text_model(C):

    return Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                C=C,
                class_weight="balanced",
                max_iter=6000,
                random_state=42
            )
        )
    ])


# =========================================================
# RECONSTRUCT ALL FOLD MODELS
# =========================================================

fold_models = {}


print("\n================================")
print("MODEL RECONSTRUCTION")
print("================================")


for fold in sorted(
    audit_base[
        "fold"
    ].unique()
):

    fold = int(fold)


    fold_test = audit_base[
        audit_base[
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


    model = make_text_model(
        fold_c[
            fold
        ]
    )


    model.fit(
        X_text[
            train_ids
        ],
        y[
            train_ids
        ]
    )


    # -----------------------------------------
    # Verify exact reconstruction
    # -----------------------------------------

    test_ids = (
        fold_test[
            "row_id"
        ]
        .values
        .astype(int)
    )


    reconstructed = (
        model
        .predict_proba(
            X_text[
                test_ids
            ]
        )[:, 1]
    )


    original_saved = (
        fold_test[
            "text_prob"
        ].values
    )


    max_diff = np.max(
        np.abs(
            reconstructed
            -
            original_saved
        )
    )


    print(
        f"Fold {fold}: "
        f"train={len(train_ids)}, "
        f"test={len(test_ids)}, "
        f"max diff={max_diff:.12g}"
    )


    if max_diff > 1e-5:

        raise RuntimeError(
            f"Fold {fold}: "
            "reconstruction failed."
        )


    fold_models[
        fold
    ] = model


# =========================================================
# COLLECT NEW COUNTERFACTUAL TEXTS
# =========================================================

counterfactual_records = []


# ENTITY
for _, row in (
    entity_all.iterrows()
):

    counterfactual_records.append({

        "condition":
            "EntitySwap",

        "row_id":
            int(
                row[
                    "row_id"
                ]
            ),

        "text":
            row[
                "entity_swap_verified"
            ]
    })


# SENTIMENT
for _, row in (
    sentiment_all.iterrows()
):

    counterfactual_records.append({

        "condition":
            "SentimentFlip",

        "row_id":
            int(
                row[
                    "row_id"
                ]
            ),

        "text":
            row[
                "sentiment_flip_verified"
            ]
    })


# NUMERIC
for _, row in (
    numeric_all.iterrows()
):

    counterfactual_records.append({

        "condition":
            "NumericMagnitude",

        "row_id":
            int(
                row[
                    "row_id"
                ]
            ),

        "text":
            row[
                "numeric_change_verified"
            ]
    })


# PARAPHRASE
for _, row in (
    paraphrase.iterrows()
):

    counterfactual_records.append({

        "condition":
            "Paraphrase",

        "row_id":
            int(
                row[
                    "row_id"
                ]
            ),

        "text":
            row[
                "paraphrase_final"
            ]
    })


counterfactual_df = pd.DataFrame(
    counterfactual_records
)


assert (
    counterfactual_df[
        "text"
    ].notna().all()
)


print("\n================================")
print("COUNTERFACTUAL TEXTS")
print("================================")

print(
    counterfactual_df[
        "condition"
    ].value_counts()
)


# =========================================================
# UNIQUE TEXT ENCODING
# =========================================================

unique_texts = (
    counterfactual_df[
        "text"
    ]
    .drop_duplicates()
    .tolist()
)


print(
    "\nUnique new texts:",
    len(unique_texts)
)


# =========================================================
# FINBERT DEVICE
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
# LOAD FINBERT
# =========================================================

print(
    "\nLoading FinBERT..."
)


tokenizer = (
    AutoTokenizer
    .from_pretrained(
        FINBERT_MODEL
    )
)


encoder = (
    AutoModel
    .from_pretrained(
        FINBERT_MODEL
    )
)


encoder.to(
    device
)

encoder.eval()


# =========================================================
# ENCODE
# =========================================================

all_embeddings = []


for start in range(
    0,
    len(unique_texts),
    BATCH_SIZE
):

    batch_texts = unique_texts[
        start:
        start + BATCH_SIZE
    ]


    encoded = tokenizer(

        batch_texts,

        padding=True,
        truncation=True,

        max_length=128,

        return_tensors="pt"
    )


    encoded = {

        key:
            value.to(device)

        for key, value
        in encoded.items()
    }


    with torch.no_grad():

        output = encoder(
            **encoded
        )


        batch_embeddings = (

            output
            .last_hidden_state[
                :,
                0,
                :
            ]

            .detach()
            .cpu()
            .numpy()
        )


    all_embeddings.append(
        batch_embeddings
    )


    print(
        f"Encoded "
        f"{min(start+BATCH_SIZE, len(unique_texts))}"
        f"/{len(unique_texts)}"
    )


new_embeddings = np.vstack(
    all_embeddings
)


assert new_embeddings.shape[1] == 768


# =========================================================
# SAVE CACHE
# =========================================================

np.savez_compressed(

    CACHE_FILE,

    texts=np.array(
        unique_texts,
        dtype=object
    ),

    embeddings=
        new_embeddings
)


embedding_lookup = {

    text:
        new_embeddings[i]

    for i, text
    in enumerate(
        unique_texts
    )
}


print(
    "\nSaved embedding cache:",
    CACHE_FILE
)


# =========================================================
# BASELINE LOOKUP
# =========================================================

baseline_columns = [

    "row_id",
    "fold",
    "symbol",
    "date",
    "text_prob",
    "market_prob",
    "equal_fusion_prob"
]


baseline = audit_base[
    baseline_columns
].copy()


# =========================================================
# ORIGINAL HEADLINE LOOKUP
# =========================================================

headline_lookup = (

    semantic[
        [
            "row_id",
            "original_headline"
        ]
    ]

    .drop_duplicates(
        "row_id"
    )
)


# =========================================================
# SCORE FUNCTION
# =========================================================

def score_condition(
    source_df,
    text_column,
    condition_name
):

    source = source_df[
        [
            "row_id",
            text_column
        ]
    ].copy()


    source = source.rename(
        columns={
            text_column:
                "perturbed_headline"
        }
    )


    source[
        "row_id"
    ] = source[
        "row_id"
    ].astype(int)


    source = source.merge(

        baseline,

        on="row_id",

        how="inner",
        validate="one_to_one"
    )


    source = source.merge(

        headline_lookup,

        on="row_id",

        how="left",
        validate="one_to_one"
    )


    all_parts = []


    for fold in sorted(
        source[
            "fold"
        ].unique()
    ):

        fold = int(fold)


        subset = source[
            source[
                "fold"
            ]
            ==
            fold
        ].copy()


        model = fold_models[
            fold
        ]


        embeddings = np.stack([

            embedding_lookup[
                text
            ]

            for text in subset[
                "perturbed_headline"
            ]

        ])


        perturbed_prob = (

            model
            .predict_proba(
                embeddings
            )[:, 1]
        )


        subset[
            "condition"
        ] = condition_name


        subset[
            "original_text_prob"
        ] = subset[
            "text_prob"
        ]


        subset[
            "perturbed_text_prob"
        ] = perturbed_prob


        subset[
            "text_delta"
        ] = (

            subset[
                "perturbed_text_prob"
            ]

            -

            subset[
                "original_text_prob"
            ]
        )


        subset[
            "text_abs_delta"
        ] = np.abs(
            subset[
                "text_delta"
            ]
        )


        subset[
            "text_flip"
        ] = (

            (
                subset[
                    "original_text_prob"
                ]
                >=
                0.5
            )

            !=

            (
                subset[
                    "perturbed_text_prob"
                ]
                >=
                0.5
            )
        ).astype(int)


        # -------------------------------------
        # Fixed equal fusion
        # -------------------------------------

        subset[
            "original_fusion_prob"
        ] = (

            0.5
            *
            subset[
                "original_text_prob"
            ]

            +

            0.5
            *
            subset[
                "market_prob"
            ]
        )


        subset[
            "perturbed_fusion_prob"
        ] = (

            0.5
            *
            subset[
                "perturbed_text_prob"
            ]

            +

            0.5
            *
            subset[
                "market_prob"
            ]
        )


        subset[
            "fusion_delta"
        ] = (

            subset[
                "perturbed_fusion_prob"
            ]

            -

            subset[
                "original_fusion_prob"
            ]
        )


        subset[
            "fusion_abs_delta"
        ] = np.abs(
            subset[
                "fusion_delta"
            ]
        )


        subset[
            "fusion_flip"
        ] = (

            (
                subset[
                    "original_fusion_prob"
                ]
                >=
                0.5
            )

            !=

            (
                subset[
                    "perturbed_fusion_prob"
                ]
                >=
                0.5
            )
        ).astype(int)


        all_parts.append(
            subset
        )


    return pd.concat(
        all_parts,
        ignore_index=True
    )


# =========================================================
# SCORE ALL CONDITIONS
# =========================================================

entity_scores = score_condition(
    entity_all,
    "entity_swap_verified",
    "EntitySwap"
)


sentiment_scores = score_condition(
    sentiment_all,
    "sentiment_flip_verified",
    "SentimentFlip"
)


numeric_scores = score_condition(
    numeric_all,
    "numeric_change_verified",
    "NumericMagnitude"
)


paraphrase_scores = score_condition(
    paraphrase,
    "paraphrase_final",
    "Paraphrase"
)


all_scores = pd.concat(

    [
        entity_scores,
        paraphrase_scores,
        sentiment_scores,
        numeric_scores
    ],

    ignore_index=True
)


# =========================================================
# CONDITION SUMMARY
# =========================================================

summary_rows = []


for condition in [

    "EntitySwap",
    "Paraphrase",
    "SentimentFlip",
    "NumericMagnitude"

]:

    subset = all_scores[
        all_scores[
            "condition"
        ]
        ==
        condition
    ]


    summary_rows.append({

        "condition":
            condition,

        "n":
            len(subset),

        "mean_signed_delta":
            subset[
                "text_delta"
            ].mean(),

        "mean_abs_delta":
            subset[
                "text_abs_delta"
            ].mean(),

        "median_abs_delta":
            subset[
                "text_abs_delta"
            ].median(),

        "p95_abs_delta":
            subset[
                "text_abs_delta"
            ].quantile(
                0.95
            ),

        "flip_rate":
            subset[
                "text_flip"
            ].mean(),

        "fusion_mean_abs_delta":
            subset[
                "fusion_abs_delta"
            ].mean(),

        "fusion_flip_rate":
            subset[
                "fusion_flip"
            ].mean()
    })


summary = pd.DataFrame(
    summary_rows
)


# =========================================================
# BOOTSTRAP MEAN |DELTA|
# =========================================================

def cluster_ci(
    data,
    value_column
):

    dates = np.array(
        sorted(
            data[
                "date"
            ].unique()
        )
    )


    date_stats = (

        data

        .groupby(
            "date"
        )

        .agg(

            value_sum=(
                value_column,
                "sum"
            ),

            n=(
                value_column,
                "size"
            )
        )

        .reindex(
            dates
        )
    )


    sums = (
        date_stats[
            "value_sum"
        ].values
    )

    counts = (
        date_stats[
            "n"
        ].values
    )


    bootstrap_values = []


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


        bootstrap_values.append(
            value
        )


    bootstrap_values = np.array(
        bootstrap_values
    )


    return (

        np.percentile(
            bootstrap_values,
            2.5
        ),

        np.percentile(
            bootstrap_values,
            97.5
        )
    )


summary[
    "mean_abs_ci_lower"
] = np.nan

summary[
    "mean_abs_ci_upper"
] = np.nan


# Formal CI mainly for sufficiently sized conditions.
for idx, row in summary.iterrows():

    condition = row[
        "condition"
    ]


    subset = all_scores[
        all_scores[
            "condition"
        ]
        ==
        condition
    ]


    if len(subset) >= 30:

        low, high = cluster_ci(
            subset,
            "text_abs_delta"
        )


        summary.loc[
            idx,
            "mean_abs_ci_lower"
        ] = low


        summary.loc[
            idx,
            "mean_abs_ci_upper"
        ] = high


# =========================================================
# MATCHED 78-ROW EXPERIMENT
# =========================================================

matched_ids = set(
    paraphrase_scores[
        "row_id"
    ]
)


entity_matched = (

    entity_scores[
        entity_scores[
            "row_id"
        ].isin(
            matched_ids
        )
    ][
        [
            "row_id",
            "date",
            "symbol",
            "text_abs_delta",
            "text_flip"
        ]
    ]

    .rename(
        columns={
            "text_abs_delta":
                "entity_abs_delta",

            "text_flip":
                "entity_flip"
        }
    )
)


para_matched = (

    paraphrase_scores[
        [
            "row_id",
            "text_abs_delta",
            "text_flip"
        ]
    ]

    .rename(
        columns={
            "text_abs_delta":
                "paraphrase_abs_delta",

            "text_flip":
                "paraphrase_flip"
        }
    )
)


shuffled_matched = (

    structural[

        (
            structural[
                "condition"
            ]
            ==
            "Shuffled"
        )

        &

        (
            structural[
                "row_id"
            ].isin(
                matched_ids
            )
        )
    ][
        [
            "row_id",
            "text_abs_delta",
            "text_flip"
        ]
    ]

    .rename(
        columns={
            "text_abs_delta":
                "shuffled_abs_delta",

            "text_flip":
                "shuffled_flip"
        }
    )
)


matched = (

    entity_matched

    .merge(
        para_matched,
        on="row_id",
        validate="one_to_one"
    )

    .merge(
        shuffled_matched,
        on="row_id",
        validate="one_to_one"
    )
)


assert len(matched) == len(
    paraphrase_scores
)


print("\n================================")
print("MATCHED COHORT")
print("================================")

print(
    "Rows:",
    len(matched)
)


# =========================================================
# MATCHED CONDITION MEANS
# =========================================================

print("\n================================")
print("MATCHED MEAN |DELTA P|")
print("================================")

print(
    "Paraphrase:",
    matched[
        "paraphrase_abs_delta"
    ].mean()
)

print(
    "Entity:",
    matched[
        "entity_abs_delta"
    ].mean()
)

print(
    "Shuffled:",
    matched[
        "shuffled_abs_delta"
    ].mean()
)


print("\n================================")
print("MATCHED FLIP RATES")
print("================================")

print(
    "Paraphrase:",
    matched[
        "paraphrase_flip"
    ].mean()
)

print(
    "Entity:",
    matched[
        "entity_flip"
    ].mean()
)

print(
    "Shuffled:",
    matched[
        "shuffled_flip"
    ].mean()
)


# =========================================================
# PAIRED DATE-CLUSTER BOOTSTRAP
# =========================================================

def paired_bootstrap(
    data,
    a,
    b
):

    temp = data.copy()


    temp[
        "difference"
    ] = (

        temp[a]
        -
        temp[b]
    )


    observed = (
        temp[
            "difference"
        ].mean()
    )


    dates = np.array(
        sorted(
            temp[
                "date"
            ].unique()
        )
    )


    grouped = (

        temp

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


    sums = (
        grouped[
            "difference_sum"
        ].values
    )

    counts = (
        grouped[
            "n"
        ].values
    )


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


    p_two_sided = min(
        1.0,
        2
        *
        min(
            p_lower,
            p_upper
        )
    )


    return {

        "observed_difference":
            observed,

        "ci_95_lower":
            lower,

        "ci_95_upper":
            upper,

        "bootstrap_p":
            p_two_sided,

        "probability_gt_zero":
            np.mean(
                boot > 0
            )
    }


# =========================================================
# CENTRAL CONTRASTS
# =========================================================

contrast_rows = []


CONTRASTS = [

    (
        "Entity_vs_Paraphrase",
        "entity_abs_delta",
        "paraphrase_abs_delta"
    ),

    (
        "Shuffled_vs_Paraphrase",
        "shuffled_abs_delta",
        "paraphrase_abs_delta"
    ),

    (
        "Entity_vs_Shuffled",
        "entity_abs_delta",
        "shuffled_abs_delta"
    )
]


print("\n================================")
print("PAIRED MATCHED CONTRASTS")
print("================================")


for name, a, b in CONTRASTS:

    result = paired_bootstrap(
        matched,
        a,
        b
    )


    contrast_rows.append({

        "contrast":
            name,

        **result
    })


    print(
        f"\n{name}"
    )

    print(
        "Difference:",
        result[
            "observed_difference"
        ]
    )

    print(
        "95% CI:",
        (
            result[
                "ci_95_lower"
            ],
            result[
                "ci_95_upper"
            ]
        )
    )

    print(
        "Bootstrap p:",
        result[
            "bootstrap_p"
        ]
    )


contrasts = pd.DataFrame(
    contrast_rows
)


# =========================================================
# EXPLORATORY SENTIMENT CASES
# =========================================================

print("\n================================")
print("SENTIMENT CASE STUDIES")
print("================================")


for _, row in (
    sentiment_scores
    .sort_values(
        "text_abs_delta",
        ascending=False
    )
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
            "perturbed_headline"
        ]
    )

    print(
        "Original P(up):",
        round(
            row[
                "original_text_prob"
            ],
            4
        )
    )

    print(
        "Perturbed P(up):",
        round(
            row[
                "perturbed_text_prob"
            ],
            4
        )
    )

    print(
        "Delta:",
        round(
            row[
                "text_delta"
            ],
            4
        )
    )


# =========================================================
# NUMERIC CASE STUDIES
# =========================================================

print("\n================================")
print("NUMERIC CASE STUDIES")
print("================================")


for _, row in (
    numeric_scores
    .sort_values(
        "text_abs_delta",
        ascending=False
    )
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
            "perturbed_headline"
        ]
    )

    print(
        "Original P(up):",
        round(
            row[
                "original_text_prob"
            ],
            4
        )
    )

    print(
        "Perturbed P(up):",
        round(
            row[
                "perturbed_text_prob"
            ],
            4
        )
    )

    print(
        "Delta:",
        round(
            row[
                "text_delta"
            ],
            4
        )
    )


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n================================")
print("CONDITION SUMMARY")
print("================================")

print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# SAVE
# =========================================================

all_scores.to_csv(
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

matched.to_csv(

    "semantic_audit/"
    "matched_entity_paraphrase_shuffled.csv",

    index=False
)


print("\nSaved:")

print(OUTPUT_ROWS)
print(OUTPUT_SUMMARY)
print(OUTPUT_CONTRASTS)

print(
    "semantic_audit/"
    "matched_entity_paraphrase_shuffled.csv"
)

print("\nStep 29 complete.")