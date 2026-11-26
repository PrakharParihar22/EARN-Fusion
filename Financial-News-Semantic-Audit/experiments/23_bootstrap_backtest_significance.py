from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score
)


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
N_BOOTSTRAPS = 5000

INPUT_FILE = Path(
    "results/rolling_temporal_predictions.csv"
)

OUTPUT_FILE = Path(
    "results/rolling_bootstrap_significance.csv"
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
print("Unique dates:", df["date"].nunique())
print("Folds:", sorted(df["fold"].unique()))


# =========================================================
# MODELS
# =========================================================

MODELS = {

    "Text":
        "text_prob",

    "Market":
        "market_prob",

    "LateFusion_Equal":
        "equal_fusion_prob",

    "LateFusion_Selected":
        "selected_fusion_prob"
}


# =========================================================
# ORIGINAL METRICS
# =========================================================

original_results = {}


for name, column in MODELS.items():

    probs = df[column].values
    actual = df["actual"].values

    preds = (
        probs >= 0.5
    ).astype(int)

    original_results[name] = {

        "auc":
            roc_auc_score(
                actual,
                probs
            ),

        "accuracy":
            accuracy_score(
                actual,
                preds
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                actual,
                preds
            )
    }


print("\n================================")
print("ORIGINAL RESULTS")
print("================================")

for name, result in original_results.items():

    print(
        f"{name:25s} "
        f"AUC={result['auc']:.4f}"
    )


# =========================================================
# DATE CLUSTERS
# =========================================================

unique_dates = np.array(
    sorted(df["date"].unique())
)

date_groups = {

    date:
        df[
            df["date"] == date
        ].index.values

    for date in unique_dates
}


# =========================================================
# BOOTSTRAP STORAGE
# =========================================================

bootstrap_aucs = {

    name: []

    for name in MODELS
}


# =========================================================
# CLUSTER BOOTSTRAP
# =========================================================

print("\nRunning cluster bootstrap...")


for b in range(N_BOOTSTRAPS):

    sampled_dates = rng.choice(
        unique_dates,
        size=len(unique_dates),
        replace=True
    )


    sampled_indices = np.concatenate([

        date_groups[date]

        for date in sampled_dates

    ])


    sample = df.loc[
        sampled_indices
    ]


    actual = sample[
        "actual"
    ].values


    # Skip rare bootstrap sample
    # containing only one class.
    if len(np.unique(actual)) < 2:
        continue


    for name, column in MODELS.items():

        auc = roc_auc_score(
            actual,
            sample[column].values
        )

        bootstrap_aucs[
            name
        ].append(
            auc
        )


    if (
        (b + 1) % 500 == 0
    ):

        print(
            f"{b+1}/{N_BOOTSTRAPS}"
        )


# =========================================================
# CONFIDENCE INTERVALS
# =========================================================

rows = []


print("\n================================")
print("95% CLUSTER-BOOTSTRAP CI")
print("================================")


for name in MODELS:

    values = np.array(
        bootstrap_aucs[name]
    )


    lower = np.percentile(
        values,
        2.5
    )

    upper = np.percentile(
        values,
        97.5
    )

    mean_bootstrap = values.mean()


    # Approximate two-sided bootstrap
    # probability around chance AUC = 0.5

    p_lower = np.mean(
        values <= 0.5
    )

    p_upper = np.mean(
        values >= 0.5
    )

    p_two_sided = min(
        1.0,
        2.0
        *
        min(
            p_lower,
            p_upper
        )
    )


    rows.append({

        "model":
            name,

        "original_auc":
            original_results[
                name
            ]["auc"],

        "bootstrap_mean_auc":
            mean_bootstrap,

        "ci_95_lower":
            lower,

        "ci_95_upper":
            upper,

        "bootstrap_p_vs_0_5":
            p_two_sided
    })


    print(
        f"\n{name}"
    )

    print(
        "Original AUC:",
        round(
            original_results[
                name
            ]["auc"],
            4
        )
    )

    print(
        "95% CI:",
        (
            round(lower, 4),
            round(upper, 4)
        )
    )

    print(
        "Approx. p vs 0.5:",
        round(
            p_two_sided,
            4
        )
    )


# =========================================================
# PAIRED DIFFERENCE:
# EQUAL FUSION VS MARKET
# =========================================================

equal_values = np.array(
    bootstrap_aucs[
        "LateFusion_Equal"
    ]
)

market_values = np.array(
    bootstrap_aucs[
        "Market"
    ]
)

text_values = np.array(
    bootstrap_aucs[
        "Text"
    ]
)


difference_market = (
    equal_values
    -
    market_values
)

difference_text = (
    equal_values
    -
    text_values
)


print("\n================================")
print("PAIRED AUC DIFFERENCES")
print("================================")


def difference_report(
    name,
    values
):

    lower = np.percentile(
        values,
        2.5
    )

    upper = np.percentile(
        values,
        97.5
    )

    mean = values.mean()


    probability_positive = np.mean(
        values > 0
    )


    print(f"\n{name}")

    print(
        "Mean difference:",
        round(mean, 4)
    )

    print(
        "95% CI:",
        (
            round(lower, 4),
            round(upper, 4)
        )
    )

    print(
        "P(diff > 0):",
        round(
            probability_positive,
            4
        )
    )


difference_report(
    "Equal fusion - Market",
    difference_market
)

difference_report(
    "Equal fusion - Text",
    difference_text
)


# =========================================================
# SAVE
# =========================================================

result_df = pd.DataFrame(
    rows
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)