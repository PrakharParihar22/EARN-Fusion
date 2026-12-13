from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
N_BOOTSTRAPS = 5000

INPUT_FILE = Path(
    "semantic_audit/"
    "structural_sensitivity_results.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "structural_control_contrasts.csv"
)

rng = np.random.default_rng(SEED)


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])


print("\n================================")
print("DATA")
print("================================")

print("Rows:", len(df))

print(
    df["condition"]
    .value_counts()
)


# =========================================================
# PIVOT TO PAIRED FORMAT
# =========================================================

abs_pivot = df.pivot(
    index=[
        "row_id",
        "fold",
        "symbol",
        "date"
    ],
    columns="condition",
    values="text_abs_delta"
).reset_index()


flip_pivot = df.pivot(
    index=[
        "row_id",
        "fold",
        "symbol",
        "date"
    ],
    columns="condition",
    values="text_flip"
).reset_index()


assert len(abs_pivot) == 2287
assert len(flip_pivot) == 2287


# =========================================================
# CONTRASTS
# =========================================================

CONTRASTS = [

    (
        "OtherStock_vs_Shuffled",
        "OtherStock_SameDate",
        "Shuffled"
    ),

    (
        "Temporal_vs_Shuffled",
        "TemporalShift",
        "Shuffled"
    ),

    (
        "NoNews_vs_Shuffled",
        "NoNews_TrainingMean",
        "Shuffled"
    ),

    (
        "OtherStock_vs_Temporal",
        "OtherStock_SameDate",
        "TemporalShift"
    )
]


# =========================================================
# CLUSTER BOOTSTRAP BY DATE
# =========================================================

def bootstrap_difference(
    pivot,
    condition_a,
    condition_b
):

    pivot = pivot.copy()

    pivot["difference"] = (
        pivot[condition_a]
        -
        pivot[condition_b]
    )


    dates = np.array(
        sorted(
            pivot["date"].unique()
        )
    )


    date_groups = {

        date:
            pivot[
                pivot["date"] == date
            ]["difference"].values

        for date in dates
    }


    bootstrap_means = []


    for _ in range(
        N_BOOTSTRAPS
    ):

        sampled_dates = rng.choice(
            dates,
            size=len(dates),
            replace=True
        )


        sampled_values = np.concatenate([

            date_groups[date]

            for date in sampled_dates

        ])


        bootstrap_means.append(
            sampled_values.mean()
        )


    bootstrap_means = np.array(
        bootstrap_means
    )


    observed = (
        pivot["difference"].mean()
    )


    ci_lower = np.percentile(
        bootstrap_means,
        2.5
    )

    ci_upper = np.percentile(
        bootstrap_means,
        97.5
    )


    probability_positive = np.mean(
        bootstrap_means > 0
    )


    p_lower = np.mean(
        bootstrap_means <= 0
    )

    p_upper = np.mean(
        bootstrap_means >= 0
    )


    p_two_sided = min(
        1.0,
        2.0 * min(
            p_lower,
            p_upper
        )
    )


    return {

        "observed_difference":
            observed,

        "ci_95_lower":
            ci_lower,

        "ci_95_upper":
            ci_upper,

        "probability_difference_gt_0":
            probability_positive,

        "bootstrap_p":
            p_two_sided
    }


# =========================================================
# RUN CONTRASTS
# =========================================================

results = []


for (
    contrast_name,
    condition_a,
    condition_b
) in CONTRASTS:


    print("\n================================")
    print(contrast_name)
    print("================================")


    # -----------------------------------------------------
    # ABSOLUTE PROBABILITY CHANGE
    # -----------------------------------------------------

    abs_result = bootstrap_difference(
        abs_pivot,
        condition_a,
        condition_b
    )


    print("\nMean |ΔP| difference:")
    print(
        abs_result[
            "observed_difference"
        ]
    )

    print(
        "95% CI:",
        (
            abs_result[
                "ci_95_lower"
            ],
            abs_result[
                "ci_95_upper"
            ]
        )
    )

    print(
        "Bootstrap p:",
        abs_result[
            "bootstrap_p"
        ]
    )


    results.append({

        "contrast":
            contrast_name,

        "metric":
            "mean_abs_delta",

        **abs_result
    })


    # -----------------------------------------------------
    # FLIP RATE DIFFERENCE
    # -----------------------------------------------------

    flip_result = bootstrap_difference(
        flip_pivot,
        condition_a,
        condition_b
    )


    print("\nFlip-rate difference:")
    print(
        flip_result[
            "observed_difference"
        ]
    )

    print(
        "95% CI:",
        (
            flip_result[
                "ci_95_lower"
            ],
            flip_result[
                "ci_95_upper"
            ]
        )
    )

    print(
        "Bootstrap p:",
        flip_result[
            "bootstrap_p"
        ]
    )


    results.append({

        "contrast":
            contrast_name,

        "metric":
            "flip_rate",

        **flip_result
    })


# =========================================================
# PER-FOLD CONTRASTS
# =========================================================

print("\n\n================================")
print("PER-FOLD ABSOLUTE DELTA CONTRASTS")
print("================================")


for (
    contrast_name,
    condition_a,
    condition_b
) in CONTRASTS:


    temp = abs_pivot.copy()

    temp[
        "difference"
    ] = (

        temp[
            condition_a
        ]

        -

        temp[
            condition_b
        ]
    )


    fold_means = (

        temp

        .groupby(
            "fold"
        )[
            "difference"
        ]

        .mean()
    )


    print(
        f"\n{contrast_name}"
    )

    print(
        fold_means.to_string()
    )


# =========================================================
# SAVE
# =========================================================

results_df = pd.DataFrame(
    results
)


results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)