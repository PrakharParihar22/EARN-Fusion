from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
N_BOOTSTRAPS = 5000

rng = np.random.default_rng(SEED)


INPUT_FILE = Path(
    "semantic_audit/"
    "distance_adjusted_pair_data.csv"
)

OUTPUT_FILE = Path(
    "semantic_audit/"
    "distance_matched_semantic_results.csv"
)


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)


# =========================================================
# DISTANCE DIFFERENCES
# =========================================================

df[
    "cosine_distance_difference"
] = (

    df[
        "finbert_cosine_distance_Entity"
    ]

    -

    df[
        "finbert_cosine_distance_Paraphrase"
    ]
)


df[
    "output_difference"
] = (

    df[
        "output_abs_delta_Entity"
    ]

    -

    df[
        "output_abs_delta_Paraphrase"
    ]
)


# =========================================================
# DATE-CLUSTER BOOTSTRAP
# =========================================================

def bootstrap_mean_difference(
    data
):

    unique_dates = np.array(
        sorted(
            data["date"].unique()
        )
    )


    groups = {

        date:
        data[
            data["date"] == date
        ]

        for date in unique_dates
    }


    bootstrap_values = []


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
                groups[date]

                for date
                in sampled_dates
            ],

            ignore_index=True
        )


        bootstrap_values.append(

            sampled[
                "output_difference"
            ].mean()
        )


    bootstrap_values = np.array(
        bootstrap_values
    )


    observed = (

        data[
            "output_difference"
        ].mean()
    )


    lower = np.percentile(
        bootstrap_values,
        2.5
    )

    upper = np.percentile(
        bootstrap_values,
        97.5
    )


    p_lower = np.mean(
        bootstrap_values <= 0
    )

    p_upper = np.mean(
        bootstrap_values >= 0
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

        "observed_difference":
            observed,

        "ci_lower":
            lower,

        "ci_upper":
            upper,

        "bootstrap_p":
            p_value
    }


# =========================================================
# CALIPERS
# =========================================================

CALIPERS = [

    0.01,
    0.02,
    0.05
]


results = []


print("\n================================")
print("DISTANCE-MATCHED ANALYSIS")
print("================================")


for caliper in CALIPERS:

    matched = df[

        np.abs(
            df[
                "cosine_distance_difference"
            ]
        )
        <=
        caliper

    ].copy()


    print("\n================================")
    print(
        f"CALIPER <= {caliper}"
    )
    print("================================")


    print(
        "Rows:",
        len(matched)
    )


    if len(matched) < 5:

        print(
            "Too few rows for analysis."
        )

        continue


    # -----------------------------------------
    # MEAN REPRESENTATION DISTANCES
    # -----------------------------------------

    entity_distance = (

        matched[
            "finbert_cosine_distance_Entity"
        ].mean()
    )


    paraphrase_distance = (

        matched[
            "finbert_cosine_distance_Paraphrase"
        ].mean()
    )


    # -----------------------------------------
    # OUTPUT SENSITIVITY
    # -----------------------------------------

    entity_delta = (

        matched[
            "output_abs_delta_Entity"
        ].mean()
    )


    paraphrase_delta = (

        matched[
            "output_abs_delta_Paraphrase"
        ].mean()
    )


    median_entity = (

        matched[
            "output_abs_delta_Entity"
        ].median()
    )


    median_paraphrase = (

        matched[
            "output_abs_delta_Paraphrase"
        ].median()
    )


    print(
        "Mean Entity distance:",
        entity_distance
    )

    print(
        "Mean Paraphrase distance:",
        paraphrase_distance
    )


    print(
        "\nMean Entity |ΔP|:",
        entity_delta
    )

    print(
        "Mean Paraphrase |ΔP|:",
        paraphrase_delta
    )


    print(
        "Median Entity |ΔP|:",
        median_entity
    )

    print(
        "Median Paraphrase |ΔP|:",
        median_paraphrase
    )


    # -----------------------------------------
    # BOOTSTRAP
    # -----------------------------------------

    stats = bootstrap_mean_difference(
        matched
    )


    print(
        "\nEntity - Paraphrase:",
        stats[
            "observed_difference"
        ]
    )

    print(
        "95% CI:",
        (
            stats[
                "ci_lower"
            ],
            stats[
                "ci_upper"
            ]
        )
    )

    print(
        "Bootstrap p:",
        stats[
            "bootstrap_p"
        ]
    )


    # -----------------------------------------
    # DIRECTION COUNTS
    # -----------------------------------------

    entity_larger = (

        matched[
            "output_abs_delta_Entity"
        ]

        >

        matched[
            "output_abs_delta_Paraphrase"
        ]
    ).sum()


    paraphrase_larger = (

        matched[
            "output_abs_delta_Entity"
        ]

        <

        matched[
            "output_abs_delta_Paraphrase"
        ]
    ).sum()


    equal = (

        matched[
            "output_abs_delta_Entity"
        ]

        ==

        matched[
            "output_abs_delta_Paraphrase"
        ]
    ).sum()


    print(
        "\nEntity effect larger:",
        entity_larger
    )

    print(
        "Paraphrase effect larger:",
        paraphrase_larger
    )

    print(
        "Equal:",
        equal
    )


    results.append({

        "caliper":
            caliper,

        "n":
            len(matched),

        "mean_entity_distance":
            entity_distance,

        "mean_paraphrase_distance":
            paraphrase_distance,

        "mean_entity_abs_delta":
            entity_delta,

        "mean_paraphrase_abs_delta":
            paraphrase_delta,

        "median_entity_abs_delta":
            median_entity,

        "median_paraphrase_abs_delta":
            median_paraphrase,

        "entity_minus_paraphrase":
            stats[
                "observed_difference"
            ],

        "ci_lower":
            stats[
                "ci_lower"
            ],

        "ci_upper":
            stats[
                "ci_upper"
            ],

        "bootstrap_p":
            stats[
                "bootstrap_p"
            ],

        "entity_larger_count":
            entity_larger,

        "paraphrase_larger_count":
            paraphrase_larger,

        "equal_count":
            equal
    })


# =========================================================
# SUMMARY
# =========================================================

results_df = pd.DataFrame(
    results
)


print("\n\n================================")
print("DISTANCE-MATCHED SUMMARY")
print("================================")

print(
    results_df.to_string(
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


print("\nSaved:")
print(OUTPUT_FILE)

print(
    "\nStep 32 complete."
)