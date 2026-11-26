from pathlib import Path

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

ROLLING_FILE = Path(
    "results/"
    "rolling_temporal_backtest.csv"
)

OUTPUT_ROWS = Path(
    "semantic_audit/"
    "decision_direction_alignment_rows.csv"
)

OUTPUT_SUMMARY = Path(
    "semantic_audit/"
    "decision_direction_alignment_summary.csv"
)

OUTPUT_CONTRASTS = Path(
    "semantic_audit/"
    "decision_direction_alignment_contrasts.csv"
)


# =========================================================
# HELPERS
# =========================================================

def as_bool(series):

    if series.dtype == bool:
        return series

    return (
        series.astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def make_model(C):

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

rolling = pd.read_csv(
    ROLLING_FILE
)


master["date"] = pd.to_datetime(
    master["date"]
)

audit["date"] = pd.to_datetime(
    audit["date"]
)


text_npz = np.load(
    TEXT_FILE
)

X_text = text_npz["X_text"]
y = text_npz["y"]
row_ids = text_npz["row_ids"]


assert np.array_equal(
    row_ids,
    master["row_id"].values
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

    for i, text
    in enumerate(cached_texts)
}


# =========================================================
# ENTITY MATCHED SET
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


matched_ids = set(
    paraphrase[
        "row_id"
    ].astype(int)
)


entity = entity[
    entity[
        "row_id"
    ]
    .astype(int)
    .isin(matched_ids)
].copy()


assert len(entity) == 78
assert len(paraphrase) == 78


# =========================================================
# LOOKUPS
# =========================================================

audit_lookup = audit.set_index(
    "row_id"
)

entity_lookup = entity.set_index(
    "row_id"
)

para_lookup = paraphrase.set_index(
    "row_id"
)


# =========================================================
# FOLD C VALUES
# =========================================================

fold_c = {}


for fold in sorted(
    audit["fold"].unique()
):

    values = (
        rolling[
            rolling["fold"] == fold
        ]["text_C"]
        .dropna()
        .unique()
    )

    if len(values) != 1:

        raise RuntimeError(
            f"Fold {fold}: "
            f"unexpected text_C {values}"
        )

    fold_c[int(fold)] = float(
        values[0]
    )


# =========================================================
# RECONSTRUCT MODELS
# =========================================================

fold_models = {}


print("\n================================")
print("MODEL RECONSTRUCTION")
print("================================")


for fold in sorted(
    audit["fold"].unique()
):

    fold = int(fold)

    fold_test = audit[
        audit["fold"] == fold
    ]

    test_start = (
        fold_test["date"].min()
    )

    train_ids = (
        master[
            master["date"] < test_start
        ]["row_id"]
        .values
        .astype(int)
    )

    model = make_model(
        fold_c[fold]
    )

    model.fit(
        X_text[train_ids],
        y[train_ids]
    )

    test_ids = (
        fold_test["row_id"]
        .values
        .astype(int)
    )

    reconstructed = (
        model.predict_proba(
            X_text[test_ids]
        )[:, 1]
    )

    saved = (
        fold_test[
            "text_prob"
        ].values
    )

    max_diff = np.max(
        np.abs(
            reconstructed - saved
        )
    )

    print(
        f"Fold {fold}: "
        f"max probability diff="
        f"{max_diff:.12g}"
    )

    if max_diff > 1e-5:

        raise RuntimeError(
            f"Fold {fold}: "
            "model reconstruction failed."
        )

    fold_models[fold] = model


# =========================================================
# ANALYSE EACH MATCHED ROW
# =========================================================

records = []


for row_id in sorted(
    matched_ids
):

    row_id = int(row_id)

    audit_row = audit_lookup.loc[
        row_id
    ]

    entity_row = entity_lookup.loc[
        row_id
    ]

    para_row = para_lookup.loc[
        row_id
    ]


    fold = int(
        audit_row["fold"]
    )

    model = fold_models[
        fold
    ]


    scaler = model.named_steps[
        "scaler"
    ]

    classifier = model.named_steps[
        "classifier"
    ]


    weight = classifier.coef_[0]

    weight_norm = np.linalg.norm(
        weight
    )


    original_embedding = (
        X_text[row_id]
    )


    entity_text = str(
        entity_row[
            "entity_swap_verified"
        ]
    )

    paraphrase_text = str(
        para_row[
            "paraphrase_final"
        ]
    )


    entity_embedding = (
        embedding_lookup[
            entity_text
        ]
    )

    paraphrase_embedding = (
        embedding_lookup[
            paraphrase_text
        ]
    )


    # Standardized representation
    original_z = scaler.transform(
        original_embedding.reshape(
            1,
            -1
        )
    )[0]


    changed = {

        "Entity":
            entity_embedding,

        "Paraphrase":
            paraphrase_embedding
    }


    for condition, embedding in (
        changed.items()
    ):

        changed_z = scaler.transform(
            embedding.reshape(
                1,
                -1
            )
        )[0]


        delta_z = (
            changed_z
            -
            original_z
        )


        displacement_l2 = np.linalg.norm(
            delta_z
        )


        displacement_rms = np.sqrt(
            np.mean(
                delta_z ** 2
            )
        )


        signed_logit_shift = float(
            np.dot(
                weight,
                delta_z
            )
        )


        abs_logit_shift = abs(
            signed_logit_shift
        )


        if (
            displacement_l2 > 0
            and
            weight_norm > 0
        ):

            signed_alignment = (

                signed_logit_shift
                /
                (
                    weight_norm
                    *
                    displacement_l2
                )
            )

            abs_alignment = abs(
                signed_alignment
            )

        else:

            signed_alignment = np.nan
            abs_alignment = np.nan


        # Classifier sensitivity per unit
        # standardized embedding movement.
        projection_efficiency = (

            abs_logit_shift
            /
            displacement_l2

            if displacement_l2 > 0

            else np.nan
        )


        original_prob = float(
            model.predict_proba(
                original_embedding.reshape(
                    1,
                    -1
                )
            )[0, 1]
        )


        changed_prob = float(
            model.predict_proba(
                embedding.reshape(
                    1,
                    -1
                )
            )[0, 1]
        )


        probability_abs_delta = abs(
            changed_prob
            -
            original_prob
        )


        records.append({

            "row_id":
                row_id,

            "fold":
                fold,

            "symbol":
                audit_row["symbol"],

            "date":
                audit_row["date"],

            "condition":
                condition,

            "original_prob":
                original_prob,

            "changed_prob":
                changed_prob,

            "probability_abs_delta":
                probability_abs_delta,

            "standardized_l2":
                displacement_l2,

            "standardized_rms":
                displacement_rms,

            "signed_logit_shift":
                signed_logit_shift,

            "abs_logit_shift":
                abs_logit_shift,

            "signed_alignment":
                signed_alignment,

            "abs_alignment":
                abs_alignment,

            "projection_efficiency":
                projection_efficiency
        })


results = pd.DataFrame(
    records
)


# =========================================================
# SUMMARY
# =========================================================

summary = (

    results

    .groupby(
        "condition"
    )

    .agg(

        n=(
            "row_id",
            "size"
        ),

        mean_probability_abs_delta=(
            "probability_abs_delta",
            "mean"
        ),

        median_probability_abs_delta=(
            "probability_abs_delta",
            "median"
        ),

        mean_standardized_rms=(
            "standardized_rms",
            "mean"
        ),

        mean_abs_logit_shift=(
            "abs_logit_shift",
            "mean"
        ),

        median_abs_logit_shift=(
            "abs_logit_shift",
            "median"
        ),

        mean_abs_alignment=(
            "abs_alignment",
            "mean"
        ),

        median_abs_alignment=(
            "abs_alignment",
            "median"
        ),

        mean_projection_efficiency=(
            "projection_efficiency",
            "mean"
        ),

        median_projection_efficiency=(
            "projection_efficiency",
            "median"
        )
    )

    .reset_index()
)


print("\n================================")
print("DECISION-DIRECTION SUMMARY")
print("================================")

print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# PAIRED TABLE
# =========================================================

METRICS = [

    "probability_abs_delta",

    "standardized_rms",

    "abs_logit_shift",

    "abs_alignment",

    "projection_efficiency"
]


# =========================================================
# DATE-CLUSTER BOOTSTRAP
# =========================================================

def paired_bootstrap(
    paired,
    entity_col,
    para_col
):

    temp = paired.copy()

    temp["difference"] = (

        temp[entity_col]
        -
        temp[para_col]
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


    groups = {

        date:
        temp[
            temp["date"] == date
        ]

        for date in dates
    }


    boot = []


    for _ in range(
        N_BOOTSTRAPS
    ):

        sampled_dates = rng.choice(
            dates,
            size=len(dates),
            replace=True
        )


        sampled = pd.concat(

            [
                groups[d]
                for d in sampled_dates
            ],

            ignore_index=True
        )


        boot.append(
            sampled[
                "difference"
            ].mean()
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
        2.0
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


for metric in METRICS:

    wide = (

        results

        .pivot(
            index=[
                "row_id",
                "fold",
                "symbol",
                "date"
            ],

            columns=
                "condition",

            values=
                metric
        )

        .reset_index()
    )


    result = paired_bootstrap(

        wide,

        "Entity",

        "Paraphrase"
    )


    contrast_rows.append({

        "metric":
            metric,

        **result
    })


contrasts = pd.DataFrame(
    contrast_rows
)


print("\n================================")
print("ENTITY - PARAPHRASE CONTRASTS")
print("================================")

print(
    contrasts.to_string(
        index=False
    )
)


# =========================================================
# DISTANCE-MATCHED 0.02 ANALYSIS
# =========================================================

distance_wide = (

    results

    .pivot(
        index=[
            "row_id",
            "fold",
            "symbol",
            "date"
        ],

        columns=
            "condition",

        values=[
            "standardized_rms",
            "abs_logit_shift",
            "abs_alignment",
            "projection_efficiency",
            "probability_abs_delta"
        ]
    )
)


distance_wide.columns = [

    f"{metric}_{condition}"

    for metric, condition
    in distance_wide.columns
]


distance_wide = (
    distance_wide.reset_index()
)


# Use FinBERT cosine caliper IDs from Step 32
step32_source = pd.read_csv(
    "semantic_audit/"
    "distance_adjusted_pair_data.csv"
)


step32_source[
    "cosine_diff"
] = (

    step32_source[
        "finbert_cosine_distance_Entity"
    ]

    -

    step32_source[
        "finbert_cosine_distance_Paraphrase"
    ]
)


caliper_ids = set(

    step32_source[

        np.abs(
            step32_source[
                "cosine_diff"
            ]
        )
        <=
        0.02

    ][
        "row_id"
    ].astype(int)
)


matched_002 = distance_wide[

    distance_wide[
        "row_id"
    ].astype(int)
    .isin(
        caliper_ids
    )

].copy()


print("\n================================")
print("0.02 FINBERT-COSINE MATCHED SUBSET")
print("================================")

print(
    "Rows:",
    len(matched_002)
)


for metric in [

    "abs_logit_shift",
    "abs_alignment",
    "projection_efficiency",
    "probability_abs_delta"

]:

    entity_col = (
        f"{metric}_Entity"
    )

    para_col = (
        f"{metric}_Paraphrase"
    )


    result = paired_bootstrap(

        matched_002[
            [
                "row_id",
                "date",
                entity_col,
                para_col
            ]
        ],

        entity_col,
        para_col
    )


    print(
        f"\n{metric}"
    )

    print(
        "Entity mean:",
        matched_002[
            entity_col
        ].mean()
    )

    print(
        "Paraphrase mean:",
        matched_002[
            para_col
        ].mean()
    )

    print(
        "Difference:",
        result[
            "difference"
        ]
    )

    print(
        "95% CI:",
        (
            result[
                "ci_lower"
            ],
            result[
                "ci_upper"
            ]
        )
    )

    print(
        "Bootstrap p:",
        result[
            "bootstrap_p"
        ]
    )


# =========================================================
# SAVE
# =========================================================

results.to_csv(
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


print("\nSaved:")
print(OUTPUT_ROWS)
print(OUTPUT_SUMMARY)
print(OUTPUT_CONTRASTS)

print("\nStep 33 complete.")