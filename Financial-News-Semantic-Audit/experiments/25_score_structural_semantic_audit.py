from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
N_BOOTSTRAPS = 5000

rng = np.random.default_rng(SEED)


# =========================================================
# FILES
# =========================================================

AUDIT_FILE = Path(
    "semantic_audit/"
    "structural_audit_controls_strict.csv"
)

MASTER_FILE = Path(
    "data/processed/"
    "all_stocks_with_split_clean_indexed.csv"
)

TEXT_FILE = Path(
    "data/processed/"
    "all_stocks_finbert_embeddings_clean.npz"
)

ROLLING_RESULTS_FILE = Path(
    "results/"
    "rolling_temporal_backtest.csv"
)

ROW_OUTPUT_FILE = Path(
    "semantic_audit/"
    "structural_sensitivity_results.csv"
)

SUMMARY_FILE = Path(
    "semantic_audit/"
    "structural_sensitivity_summary.csv"
)

BOOTSTRAP_FILE = Path(
    "semantic_audit/"
    "structural_sensitivity_bootstrap.csv"
)


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_headline(text):

    if pd.isna(text):
        return None

    text = str(text)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# LOAD DATA
# =========================================================

audit = pd.read_csv(
    AUDIT_FILE
)

master = pd.read_csv(
    MASTER_FILE
)

rolling_results = pd.read_csv(
    ROLLING_RESULTS_FILE
)

text_data = np.load(
    TEXT_FILE
)


audit["date"] = pd.to_datetime(
    audit["date"]
)

audit["shuffled_source_date"] = pd.to_datetime(
    audit["shuffled_source_date"]
)

audit["temporal_shift_source_date"] = pd.to_datetime(
    audit["temporal_shift_source_date"]
)

master["date"] = pd.to_datetime(
    master["date"]
)


X_text = text_data[
    "X_text"
]

y = text_data[
    "y"
]

row_ids = text_data[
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
    "Audit rows:",
    len(audit)
)

print(
    "Text embeddings:",
    X_text.shape
)

print(
    "Folds:",
    sorted(
        audit["fold"].unique()
    )
)


# =========================================================
# MASTER LOOKUP
# =========================================================

master["headline_clean"] = (
    master[
        "representative_headline"
    ]
    .apply(
        normalize_headline
    )
)


row_lookup = {

    (
        row["symbol"],
        row["date"]
    ):
        int(row["row_id"])

    for _, row
    in master.iterrows()
}


# =========================================================
# MAP PERTURBATIONS TO SOURCE ROW IDs
# =========================================================

shuffled_source_ids = []

other_source_ids = []

temporal_source_ids = []


for _, row in audit.iterrows():

    # -----------------------------------------------------
    # SHUFFLED
    # -----------------------------------------------------

    shuffle_key = (

        row[
            "shuffled_source_symbol"
        ],

        row[
            "shuffled_source_date"
        ]
    )


    if shuffle_key not in row_lookup:

        raise RuntimeError(
            f"Missing shuffled source: "
            f"{shuffle_key}"
        )


    shuffled_source_ids.append(
        row_lookup[
            shuffle_key
        ]
    )


    # -----------------------------------------------------
    # OTHER STOCK, SAME DATE
    # -----------------------------------------------------

    other_key = (

        row[
            "wrong_company_source_symbol"
        ],

        row["date"]
    )


    if other_key not in row_lookup:

        raise RuntimeError(
            f"Missing other-stock source: "
            f"{other_key}"
        )


    other_source_ids.append(
        row_lookup[
            other_key
        ]
    )


    # -----------------------------------------------------
    # TEMPORAL SHIFT
    # -----------------------------------------------------

    temporal_key = (

        row["symbol"],

        row[
            "temporal_shift_source_date"
        ]
    )


    if temporal_key not in row_lookup:

        raise RuntimeError(
            f"Missing temporal source: "
            f"{temporal_key}"
        )


    temporal_source_ids.append(
        row_lookup[
            temporal_key
        ]
    )


audit[
    "shuffled_source_row_id"
] = shuffled_source_ids

audit[
    "other_source_row_id"
] = other_source_ids

audit[
    "temporal_source_row_id"
] = temporal_source_ids


# =========================================================
# VERIFY SOURCE HEADLINES
# =========================================================

def verify_source(
    headline_column,
    source_id_column
):

    mismatches = 0


    for _, row in audit.iterrows():

        source_id = int(
            row[
                source_id_column
            ]
        )


        source_headline = (
            master.loc[
                master["row_id"]
                ==
                source_id,
                "representative_headline"
            ]
            .iloc[0]
        )


        if (
            normalize_headline(
                source_headline
            )
            !=
            normalize_headline(
                row[
                    headline_column
                ]
            )
        ):

            mismatches += 1


    return mismatches


print("\n================================")
print("SOURCE VERIFICATION")
print("================================")


print(
    "Shuffled mismatches:",
    verify_source(
        "shuffled_headline",
        "shuffled_source_row_id"
    )
)

print(
    "Other-stock mismatches:",
    verify_source(
        "wrong_company_headline",
        "other_source_row_id"
    )
)

print(
    "Temporal mismatches:",
    verify_source(
        "temporal_shift_headline",
        "temporal_source_row_id"
    )
)


# =========================================================
# GET TEXT C FOR EACH FOLD
# =========================================================

fold_c = {}


for fold in sorted(
    audit["fold"].unique()
):

    values = (
        rolling_results[
            rolling_results["fold"]
            ==
            fold
        ]["text_C"]
        .dropna()
        .unique()
    )


    if len(values) != 1:

        raise RuntimeError(
            f"Fold {fold}: "
            f"unexpected text C values "
            f"{values}"
        )


    fold_c[
        int(fold)
    ] = float(
        values[0]
    )


print("\n================================")
print("FOLD TEXT C VALUES")
print("================================")

print(fold_c)


# =========================================================
# MODEL HELPER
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
# RESULT STORAGE
# =========================================================

records = []


# =========================================================
# PROCESS EACH ROLLING FOLD
# =========================================================

for fold in sorted(
    audit["fold"].unique()
):

    fold = int(fold)


    print("\n\n================================")
    print(
        f"FOLD {fold}"
    )
    print("================================")


    fold_audit = audit[
        audit["fold"]
        ==
        fold
    ].copy()


    # -----------------------------------------------------
    # OUTER TEST START
    # -----------------------------------------------------

    test_start = (
        fold_audit[
            "date"
        ].min()
    )


    # Everything before test start
    # was available for training.
    outer_train_mask = (
        master["date"]
        <
        test_start
    ).values


    train_indices = (
        master.loc[
            outer_train_mask,
            "row_id"
        ]
        .values
        .astype(int)
    )


    print(
        "Outer training rows:",
        len(train_indices)
    )

    print(
        "Audit rows:",
        len(fold_audit)
    )


    # -----------------------------------------------------
    # RECONSTRUCT FOLD TEXT MODEL
    # -----------------------------------------------------

    C = fold_c[
        fold
    ]


    model = make_text_model(
        C
    )


    model.fit(
        X_text[
            train_indices
        ],
        y[
            train_indices
        ]
    )


    # -----------------------------------------------------
    # NO-NEWS REPRESENTATION
    # -----------------------------------------------------
    #
    # Mean text embedding from the
    # fold's historical training data.
    # -----------------------------------------------------

    no_news_embedding = (

        X_text[
            train_indices
        ]
        .mean(
            axis=0,
            keepdims=True
        )
    )


    # -----------------------------------------------------
    # ORIGINAL ROW IDS
    # -----------------------------------------------------

    original_ids = (
        fold_audit[
            "row_id"
        ]
        .values
        .astype(int)
    )


    original_embeddings = (
        X_text[
            original_ids
        ]
    )


    original_probs = (

        model
        .predict_proba(
            original_embeddings
        )[:, 1]
    )


    # -----------------------------------------------------
    # VERIFY AGAINST ROLLING BACKTEST
    # -----------------------------------------------------

    saved_original_probs = (
        fold_audit[
            "text_prob"
        ].values
    )


    max_difference = np.max(
        np.abs(
            original_probs
            -
            saved_original_probs
        )
    )


    print(
        "Max reconstructed probability "
        "difference:",
        max_difference
    )


    if max_difference > 1e-5:

        raise RuntimeError(
            f"Fold {fold}: "
            "reconstructed text model "
            "does not match rolling "
            "backtest."
        )


    # -----------------------------------------------------
    # PERTURBATION EMBEDDINGS
    # -----------------------------------------------------

    shuffled_embeddings = (
        X_text[
            fold_audit[
                "shuffled_source_row_id"
            ]
            .values
            .astype(int)
        ]
    )


    other_embeddings = (
        X_text[
            fold_audit[
                "other_source_row_id"
            ]
            .values
            .astype(int)
        ]
    )


    temporal_embeddings = (
        X_text[
            fold_audit[
                "temporal_source_row_id"
            ]
            .values
            .astype(int)
        ]
    )


    no_news_embeddings = np.repeat(
        no_news_embedding,
        len(fold_audit),
        axis=0
    )


    perturbations = {

        "Shuffled":
            shuffled_embeddings,

        "OtherStock_SameDate":
            other_embeddings,

        "TemporalShift":
            temporal_embeddings,

        "NoNews_TrainingMean":
            no_news_embeddings
    }


    market_probs = (
        fold_audit[
            "market_prob"
        ].values
    )


    original_fusion_probs = (

        0.5
        *
        original_probs

        +

        0.5
        *
        market_probs
    )


    # Verify fusion baseline too
    saved_fusion_probs = (
        fold_audit[
            "equal_fusion_prob"
        ].values
    )


    fusion_difference = np.max(
        np.abs(
            original_fusion_probs
            -
            saved_fusion_probs
        )
    )


    print(
        "Max fusion reconstruction "
        "difference:",
        fusion_difference
    )


    if fusion_difference > 1e-5:

        raise RuntimeError(
            f"Fold {fold}: fusion "
            "reconstruction mismatch."
        )


    # =====================================================
    # SCORE CONDITIONS
    # =====================================================

    for condition, embeddings in (
        perturbations.items()
    ):


        perturbed_text_probs = (

            model
            .predict_proba(
                embeddings
            )[:, 1]
        )


        perturbed_fusion_probs = (

            0.5
            *
            perturbed_text_probs

            +

            0.5
            *
            market_probs
        )


        text_delta = (
            perturbed_text_probs
            -
            original_probs
        )


        fusion_delta = (
            perturbed_fusion_probs
            -
            original_fusion_probs
        )


        text_flip = (

            (
                original_probs
                >=
                0.5
            )

            !=

            (
                perturbed_text_probs
                >=
                0.5
            )
        )


        fusion_flip = (

            (
                original_fusion_probs
                >=
                0.5
            )

            !=

            (
                perturbed_fusion_probs
                >=
                0.5
            )
        )


        for i, (
            _,
            row
        ) in enumerate(
            fold_audit.iterrows()
        ):


            records.append({

                "fold":
                    fold,

                "row_id":
                    int(
                        row[
                            "row_id"
                        ]
                    ),

                "symbol":
                    row[
                        "symbol"
                    ],

                "date":
                    row[
                        "date"
                    ],

                "actual":
                    int(
                        row[
                            "actual"
                        ]
                    ),

                "condition":
                    condition,

                "original_text_prob":
                    float(
                        original_probs[i]
                    ),

                "perturbed_text_prob":
                    float(
                        perturbed_text_probs[i]
                    ),

                "text_delta":
                    float(
                        text_delta[i]
                    ),

                "text_abs_delta":
                    float(
                        abs(
                            text_delta[i]
                        )
                    ),

                "text_flip":
                    int(
                        text_flip[i]
                    ),

                "market_prob":
                    float(
                        market_probs[i]
                    ),

                "original_fusion_prob":
                    float(
                        original_fusion_probs[i]
                    ),

                "perturbed_fusion_prob":
                    float(
                        perturbed_fusion_probs[i]
                    ),

                "fusion_delta":
                    float(
                        fusion_delta[i]
                    ),

                "fusion_abs_delta":
                    float(
                        abs(
                            fusion_delta[i]
                        )
                    ),

                "fusion_flip":
                    int(
                        fusion_flip[i]
                    )
            })


# =========================================================
# ROW-LEVEL RESULTS
# =========================================================

results = pd.DataFrame(
    records
)


print("\n\n================================")
print("ROW RESULTS")
print("================================")

print(
    "Rows:",
    len(results)
)

print(
    results[
        "condition"
    ].value_counts()
)


# =========================================================
# SUMMARY
# =========================================================

summary_rows = []


for condition in (
    results[
        "condition"
    ].unique()
):

    subset = results[
        results["condition"]
        ==
        condition
    ]


    # TEXT
    summary_rows.append({

        "condition":
            condition,

        "model":
            "Text",

        "samples":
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
            ].mean()
    })


    # FUSION
    summary_rows.append({

        "condition":
            condition,

        "model":
            "EqualLateFusion",

        "samples":
            len(subset),

        "mean_signed_delta":
            subset[
                "fusion_delta"
            ].mean(),

        "mean_abs_delta":
            subset[
                "fusion_abs_delta"
            ].mean(),

        "median_abs_delta":
            subset[
                "fusion_abs_delta"
            ].median(),

        "p95_abs_delta":
            subset[
                "fusion_abs_delta"
            ].quantile(
                0.95
            ),

        "flip_rate":
            subset[
                "fusion_flip"
            ].mean()
    })


summary = pd.DataFrame(
    summary_rows
)


# =========================================================
# DATE-CLUSTER BOOTSTRAP
# =========================================================

bootstrap_rows = []


def cluster_bootstrap(
    subset,
    abs_delta_column,
    flip_column
):

    dates = np.array(
        sorted(
            subset[
                "date"
            ].unique()
        )
    )


    # Aggregate statistics per date
    date_stats = (

        subset

        .groupby(
            "date"
        )

        .agg(

            abs_sum=(
                abs_delta_column,
                "sum"
            ),

            flip_sum=(
                flip_column,
                "sum"
            ),

            n=(
                flip_column,
                "size"
            )
        )

        .reindex(
            dates
        )
    )


    abs_sums = (
        date_stats[
            "abs_sum"
        ].values
    )

    flip_sums = (
        date_stats[
            "flip_sum"
        ].values
    )

    counts = (
        date_stats[
            "n"
        ].values
    )


    mean_abs_values = []
    flip_values = []


    for _ in range(
        N_BOOTSTRAPS
    ):

        sampled = rng.integers(
            0,
            len(dates),
            size=len(dates)
        )


        total_n = (
            counts[
                sampled
            ].sum()
        )


        mean_abs = (

            abs_sums[
                sampled
            ].sum()

            /

            total_n
        )


        flip_rate = (

            flip_sums[
                sampled
            ].sum()

            /

            total_n
        )


        mean_abs_values.append(
            mean_abs
        )

        flip_values.append(
            flip_rate
        )


    mean_abs_values = np.array(
        mean_abs_values
    )

    flip_values = np.array(
        flip_values
    )


    return {

        "mean_abs_ci_lower":
            np.percentile(
                mean_abs_values,
                2.5
            ),

        "mean_abs_ci_upper":
            np.percentile(
                mean_abs_values,
                97.5
            ),

        "flip_ci_lower":
            np.percentile(
                flip_values,
                2.5
            ),

        "flip_ci_upper":
            np.percentile(
                flip_values,
                97.5
            )
    }


for condition in (
    results[
        "condition"
    ].unique()
):

    subset = results[
        results[
            "condition"
        ]
        ==
        condition
    ]


    # TEXT BOOTSTRAP
    text_ci = cluster_bootstrap(

        subset,

        "text_abs_delta",

        "text_flip"
    )


    bootstrap_rows.append({

        "condition":
            condition,

        "model":
            "Text",

        **text_ci
    })


    # FUSION BOOTSTRAP
    fusion_ci = cluster_bootstrap(

        subset,

        "fusion_abs_delta",

        "fusion_flip"
    )


    bootstrap_rows.append({

        "condition":
            condition,

        "model":
            "EqualLateFusion",

        **fusion_ci
    })


bootstrap_df = pd.DataFrame(
    bootstrap_rows
)


# =========================================================
# MERGE SUMMARY + CIs
# =========================================================

final_summary = summary.merge(

    bootstrap_df,

    on=[
        "condition",
        "model"
    ],

    how="left"
)


# =========================================================
# PER-FOLD ANALYSIS
# =========================================================

fold_summary = (

    results

    .groupby(
        [
            "fold",
            "condition"
        ]
    )

    .agg(

        text_mean_abs_delta=(
            "text_abs_delta",
            "mean"
        ),

        text_flip_rate=(
            "text_flip",
            "mean"
        ),

        fusion_mean_abs_delta=(
            "fusion_abs_delta",
            "mean"
        ),

        fusion_flip_rate=(
            "fusion_flip",
            "mean"
        )
    )

    .reset_index()
)


# =========================================================
# PRINT SUMMARY
# =========================================================

print("\n================================")
print("STRUCTURAL SENSITIVITY SUMMARY")
print("================================")


print(
    final_summary[
        [
            "condition",
            "model",
            "samples",
            "mean_signed_delta",
            "mean_abs_delta",
            "median_abs_delta",
            "p95_abs_delta",
            "flip_rate",
            "mean_abs_ci_lower",
            "mean_abs_ci_upper",
            "flip_ci_lower",
            "flip_ci_upper"
        ]
    ].to_string(
        index=False
    )
)


print("\n================================")
print("PER-FOLD SENSITIVITY")
print("================================")

print(
    fold_summary.to_string(
        index=False
    )
)


# =========================================================
# SAVE
# =========================================================

results.to_csv(
    ROW_OUTPUT_FILE,
    index=False
)

final_summary.to_csv(
    SUMMARY_FILE,
    index=False
)

bootstrap_df.to_csv(
    BOOTSTRAP_FILE,
    index=False
)

fold_summary.to_csv(
    "semantic_audit/"
    "structural_sensitivity_per_fold.csv",
    index=False
)


print("\nSaved:")
print(ROW_OUTPUT_FILE)
print(SUMMARY_FILE)
print(BOOTSTRAP_FILE)

print("\nStep 25 complete.")