from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
N_BOOTSTRAPS = 5000

rng = np.random.default_rng(SEED)


INPUT_FILE = Path(
    "semantic_audit/"
    "representation_distance_rows.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "distance_adjusted_entity_paraphrase.csv"
)


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)


# =========================================================
# KEEP ENTITY + PARAPHRASE
# =========================================================

subset = df[
    df["condition"].isin(
        [
            "Entity",
            "Paraphrase"
        ]
    )
].copy()


# =========================================================
# CREATE WIDE MATCHED TABLE
# =========================================================

wide = subset.pivot(
    index=[
        "row_id",
        "fold",
        "symbol",
        "date"
    ],
    columns="condition",
    values=[
        "output_abs_delta",
        "lexical_distance",
        "finbert_cosine_distance",
        "standardized_rms_distance"
    ]
)


wide.columns = [
    f"{metric}_{condition}"
    for metric, condition
    in wide.columns
]


wide = wide.reset_index()


assert len(wide) == 78


# =========================================================
# OUTPUT DIFFERENCE
# =========================================================

wide["output_difference"] = (

    wide[
        "output_abs_delta_Entity"
    ]

    -

    wide[
        "output_abs_delta_Paraphrase"
    ]
)


print("\n================================")
print("MATCHED DATA")
print("================================")

print(
    "Rows:",
    len(wide)
)

print(
    "Unadjusted output difference:",
    wide[
        "output_difference"
    ].mean()
)


# =========================================================
# REGRESSION
# =========================================================
#
# y = Entity output change - Paraphrase output change
#
# distance difference =
# Entity representation distance
# -
# Paraphrase representation distance
#
# mean distance controls for general perturbation magnitude.
#
# Intercept:
# expected Entity-vs-Paraphrase output difference
# when representation distances are equal,
# at a typical overall representation distance.
# =========================================================

def run_adjustment(
    data,
    metric
):

    entity_col = (
        f"{metric}_Entity"
    )

    para_col = (
        f"{metric}_Paraphrase"
    )


    temp = data.copy()


    temp[
        "distance_difference"
    ] = (

        temp[
            entity_col
        ]

        -

        temp[
            para_col
        ]
    )


    temp[
        "mean_distance"
    ] = (

        temp[
            entity_col
        ]

        +

        temp[
            para_col
        ]

    ) / 2.0


    mean_reference = (
        temp[
            "mean_distance"
        ].mean()
    )


    temp[
        "mean_distance_centered"
    ] = (

        temp[
            "mean_distance"
        ]

        -

        mean_reference
    )


    # -----------------------------------------------------
    # SUPPORT / OVERLAP DIAGNOSTICS
    # -----------------------------------------------------

    d = temp[
        "distance_difference"
    ]


    print("\n================================")
    print(metric)
    print("================================")

    print(
        "Mean entity distance:",
        temp[
            entity_col
        ].mean()
    )

    print(
        "Mean paraphrase distance:",
        temp[
            para_col
        ].mean()
    )

    print(
        "Mean distance difference:",
        d.mean()
    )

    print(
        "Distance-difference range:",
        (
            d.min(),
            d.max()
        )
    )

    print(
        "Entity farther than paraphrase:",
        int(
            (d > 0).sum()
        ),
        "/",
        len(d)
    )

    print(
        "|distance difference| <= 0.01:",
        int(
            (np.abs(d) <= 0.01).sum()
        )
    )

    print(
        "|distance difference| <= 0.02:",
        int(
            (np.abs(d) <= 0.02).sum()
        )
    )

    print(
        "|distance difference| <= 0.05:",
        int(
            (np.abs(d) <= 0.05).sum()
        )
    )


    # -----------------------------------------------------
    # OLS
    # -----------------------------------------------------
    #
    # output_difference =
    #
    # beta0
    # +
    # beta1 * distance_difference
    # +
    # beta2 * centered mean distance
    #
    # beta0 is the key adjusted contrast.
    # -----------------------------------------------------

    y = temp[
        "output_difference"
    ].values


    X = np.column_stack([

        np.ones(
            len(temp)
        ),

        temp[
            "distance_difference"
        ].values,

        temp[
            "mean_distance_centered"
        ].values
    ])


    beta = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )[0]


    observed_intercept = (
        beta[0]
    )

    observed_distance_slope = (
        beta[1]
    )

    observed_mean_distance_slope = (
        beta[2]
    )


    print(
        "\nAdjusted Entity - Paraphrase:",
        observed_intercept
    )

    print(
        "Distance-difference slope:",
        observed_distance_slope
    )

    print(
        "Mean-distance slope:",
        observed_mean_distance_slope
    )


    # =====================================================
    # DATE-CLUSTER BOOTSTRAP
    # =====================================================

    unique_dates = np.array(
        sorted(
            temp[
                "date"
            ].unique()
        )
    )


    date_groups = {

        date:
        temp[
            temp["date"]
            ==
            date
        ]

        for date in unique_dates
    }


    intercept_boot = []

    slope_boot = []


    for _ in range(
        N_BOOTSTRAPS
    ):

        sampled_dates = rng.choice(
            unique_dates,
            size=len(unique_dates),
            replace=True
        )


        sampled = pd.concat(
            [
                date_groups[date]
                for date
                in sampled_dates
            ],
            ignore_index=True
        )


        # Re-center inside bootstrap sample.
        sample_reference = (
            sampled[
                "mean_distance"
            ].mean()
        )


        sampled[
            "mean_distance_centered_boot"
        ] = (

            sampled[
                "mean_distance"
            ]

            -

            sample_reference
        )


        y_boot = sampled[
            "output_difference"
        ].values


        X_boot = np.column_stack([

            np.ones(
                len(sampled)
            ),

            sampled[
                "distance_difference"
            ].values,

            sampled[
                "mean_distance_centered_boot"
            ].values
        ])


        beta_boot = np.linalg.lstsq(
            X_boot,
            y_boot,
            rcond=None
        )[0]


        intercept_boot.append(
            beta_boot[0]
        )

        slope_boot.append(
            beta_boot[1]
        )


    intercept_boot = np.array(
        intercept_boot
    )


    slope_boot = np.array(
        slope_boot
    )


    lower = np.percentile(
        intercept_boot,
        2.5
    )

    upper = np.percentile(
        intercept_boot,
        97.5
    )


    p_lower = np.mean(
        intercept_boot <= 0
    )

    p_upper = np.mean(
        intercept_boot >= 0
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


    print("\n--------------------------------")
    print("ADJUSTED CONTRAST")
    print("--------------------------------")

    print(
        "Entity - Paraphrase:",
        observed_intercept
    )

    print(
        "95% CI:",
        (
            lower,
            upper
        )
    )

    print(
        "Bootstrap p:",
        p_value
    )


    return {

        "metric":
            metric,

        "n":
            len(temp),

        "unadjusted_difference":
            temp[
                "output_difference"
            ].mean(),

        "mean_entity_distance":
            temp[
                entity_col
            ].mean(),

        "mean_paraphrase_distance":
            temp[
                para_col
            ].mean(),

        "mean_distance_difference":
            d.mean(),

        "distance_difference_min":
            d.min(),

        "distance_difference_max":
            d.max(),

        "entity_farther_count":
            int(
                (d > 0).sum()
            ),

        "near_equal_001":
            int(
                (
                    np.abs(d)
                    <=
                    0.01
                ).sum()
            ),

        "near_equal_002":
            int(
                (
                    np.abs(d)
                    <=
                    0.02
                ).sum()
            ),

        "near_equal_005":
            int(
                (
                    np.abs(d)
                    <=
                    0.05
                ).sum()
            ),

        "adjusted_difference":
            observed_intercept,

        "adjusted_ci_lower":
            lower,

        "adjusted_ci_upper":
            upper,

        "bootstrap_p":
            p_value,

        "distance_difference_slope":
            observed_distance_slope,

        "mean_distance_slope":
            observed_mean_distance_slope
    }


# =========================================================
# RUN THREE DISTANCE DEFINITIONS
# =========================================================

results = []


for metric in [

    "lexical_distance",

    "finbert_cosine_distance",

    "standardized_rms_distance"

]:

    results.append(
        run_adjustment(
            wide,
            metric
        )
    )


results_df = pd.DataFrame(
    results
)


# =========================================================
# PRINT FINAL TABLE
# =========================================================

print("\n\n================================")
print("DISTANCE-ADJUSTED SUMMARY")
print("================================")

print(
    results_df[
        [
            "metric",
            "n",
            "unadjusted_difference",
            "adjusted_difference",
            "adjusted_ci_lower",
            "adjusted_ci_upper",
            "bootstrap_p",
            "entity_farther_count",
            "near_equal_002"
        ]
    ].to_string(
        index=False
    )
)


# =========================================================
# SAVE
# =========================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


wide.to_csv(
    "semantic_audit/"
    "distance_adjusted_pair_data.csv",
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print(
    "semantic_audit/"
    "distance_adjusted_pair_data.csv"
)

print("\nStep 31 complete.")