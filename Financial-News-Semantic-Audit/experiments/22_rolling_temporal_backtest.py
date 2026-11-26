from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef
)


# =========================================================
# SETTINGS
# =========================================================

N_FOLDS = 5

INITIAL_TRAIN_FRACTION = 0.50

INNER_VALIDATION_FRACTION = 0.15

C_VALUES = [
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0
]

ALPHAS = np.linspace(
    0.0,
    1.0,
    21
)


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

MARKET_FILE = Path(
    "data/processed/"
    "all_stocks_market_sequences_clean.npz"
)

RESULT_FILE = Path(
    "results/"
    "rolling_temporal_backtest.csv"
)

PREDICTION_FILE = Path(
    "results/"
    "rolling_temporal_predictions.csv"
)


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_headline(text):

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
# LOAD
# =========================================================

master = pd.read_csv(
    MASTER_FILE
)

master["date"] = pd.to_datetime(
    master["date"]
)

master = master.sort_values(
    "row_id"
).reset_index(drop=True)

master["headline_clean"] = (
    master["representative_headline"]
    .apply(normalize_headline)
)


text = np.load(
    TEXT_FILE
)

market = np.load(
    MARKET_FILE
)


X_text = text["X_text"]

X_market = market[
    "X_market"
]

X_market = X_market.reshape(
    len(X_market),
    -1
)

y = text["y"]

dates = pd.to_datetime(
    text["dates"]
)

symbols = text["symbols"]

row_ids = text["row_ids"]


# =========================================================
# ALIGNMENT
# =========================================================

assert np.array_equal(
    row_ids,
    master["row_id"].values
)

assert np.array_equal(
    row_ids,
    market["row_ids"]
)

assert np.array_equal(
    y,
    market["y"]
)


print("\n================================")
print("DATA VERIFIED")
print("================================")

print("Rows:", len(y))

print(
    "Text:",
    X_text.shape
)

print(
    "Market:",
    X_market.shape
)


# =========================================================
# UNIQUE DATES
# =========================================================

unique_dates = np.array(
    sorted(
        master[
            "date"
        ].unique()
    ),
    dtype="datetime64[ns]"
)


n_dates = len(
    unique_dates
)


initial_end = int(
    n_dates
    *
    INITIAL_TRAIN_FRACTION
)


remaining_dates = (
    unique_dates[
        initial_end:
    ]
)


test_blocks = np.array_split(
    remaining_dates,
    N_FOLDS
)


print(
    "\nUnique dates:",
    n_dates
)

print(
    "Initial training dates:",
    initial_end
)


# =========================================================
# HELPERS
# =========================================================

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


def choose_c(
    X,
    train_mask,
    val_mask
):

    best_c = None
    best_auc = -np.inf


    for C in C_VALUES:

        model = make_model(
            C
        )

        model.fit(
            X[train_mask],
            y[train_mask]
        )

        probs = (
            model.predict_proba(
                X[val_mask]
            )[:, 1]
        )

        auc = roc_auc_score(
            y[val_mask],
            probs
        )


        if auc > best_auc:

            best_auc = auc
            best_c = C


    return (
        best_c,
        best_auc
    )


def metrics(
    actual,
    probs
):

    preds = (
        probs >= 0.5
    ).astype(int)


    return {

        "accuracy":
            accuracy_score(
                actual,
                preds
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                actual,
                preds
            ),

        "f1":
            f1_score(
                actual,
                preds,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                actual,
                probs
            ),

        "mcc":
            matthews_corrcoef(
                actual,
                preds
            )
    }


# =========================================================
# STORAGE
# =========================================================

fold_results = []

prediction_records = []


# =========================================================
# OUTER TEMPORAL FOLDS
# =========================================================

for fold_number, test_dates in enumerate(
    test_blocks,
    start=1
):

    if len(test_dates) == 0:
        continue


    test_start = pd.Timestamp(
        test_dates[0]
    )

    test_end = pd.Timestamp(
        test_dates[-1]
    )


    # -----------------------------------------------------
    # EVERYTHING BEFORE OUTER TEST = DEVELOPMENT
    # -----------------------------------------------------

    outer_train_raw = (
        master["date"]
        <
        test_start
    ).values


    outer_test_raw = (
        (
            master["date"]
            >=
            test_start
        )
        &
        (
            master["date"]
            <=
            test_end
        )
    ).values


    # -----------------------------------------------------
    # INNER CHRONOLOGICAL TRAIN/VALIDATION
    # -----------------------------------------------------

    outer_train_dates = np.array(
        sorted(
            master.loc[
                outer_train_raw,
                "date"
            ].unique()
        ),
        dtype="datetime64[ns]"
    )


    inner_val_size = max(
        1,
        int(
            len(
                outer_train_dates
            )
            *
            INNER_VALIDATION_FRACTION
        )
    )


    inner_train_dates = (
        outer_train_dates[
            :-inner_val_size
        ]
    )

    inner_val_dates = (
        outer_train_dates[
            -inner_val_size:
        ]
    )


    inner_train_raw = (
        master["date"].isin(
            inner_train_dates
        )
    ).values


    inner_val_raw = (
        master["date"].isin(
            inner_val_dates
        )
    ).values


    # =====================================================
    # EXACT HEADLINE PURGING
    # =====================================================

    inner_train_headlines = set(
        master.loc[
            inner_train_raw,
            "headline_clean"
        ]
    )


    inner_val_mask = (
        inner_val_raw
        &
        ~master[
            "headline_clean"
        ].isin(
            inner_train_headlines
        ).values
    )


    inner_train_mask = (
        inner_train_raw
    )


    # Outer test may not contain anything
    # previously seen anywhere in outer train.

    outer_train_headlines = set(
        master.loc[
            outer_train_raw,
            "headline_clean"
        ]
    )


    outer_test_mask = (
        outer_test_raw
        &
        ~master[
            "headline_clean"
        ].isin(
            outer_train_headlines
        ).values
    )


    print(
        "\n\n================================"
    )

    print(
        f"FOLD {fold_number}"
    )

    print(
        "================================"
    )

    print(
        "Test dates:",
        test_start,
        "to",
        test_end
    )

    print(
        "Inner train rows:",
        inner_train_mask.sum()
    )

    print(
        "Inner validation rows:",
        inner_val_mask.sum()
    )

    print(
        "Outer test rows:",
        outer_test_mask.sum()
    )


    # -----------------------------------------------------
    # SAFETY
    # -----------------------------------------------------

    if (
        len(
            np.unique(
                y[
                    inner_val_mask
                ]
            )
        )
        < 2
    ):

        print(
            "Skipping fold: validation "
            "contains one class."
        )

        continue


    if (
        len(
            np.unique(
                y[
                    outer_test_mask
                ]
            )
        )
        < 2
    ):

        print(
            "Skipping fold: test "
            "contains one class."
        )

        continue


    # =====================================================
    # SELECT TEXT C
    # =====================================================

    text_c, text_val_auc = (
        choose_c(
            X_text,
            inner_train_mask,
            inner_val_mask
        )
    )


    # =====================================================
    # SELECT MARKET C
    # =====================================================

    market_c, market_val_auc = (
        choose_c(
            X_market,
            inner_train_mask,
            inner_val_mask
        )
    )


    print(
        "Text best C:",
        text_c,
        "| Val AUC:",
        round(
            text_val_auc,
            4
        )
    )

    print(
        "Market best C:",
        market_c,
        "| Val AUC:",
        round(
            market_val_auc,
            4
        )
    )


    # =====================================================
    # INNER MODELS FOR ALPHA SELECTION
    # =====================================================

    text_inner = make_model(
        text_c
    )

    market_inner = make_model(
        market_c
    )


    text_inner.fit(
        X_text[
            inner_train_mask
        ],
        y[
            inner_train_mask
        ]
    )

    market_inner.fit(
        X_market[
            inner_train_mask
        ],
        y[
            inner_train_mask
        ]
    )


    text_val_probs = (
        text_inner.predict_proba(
            X_text[
                inner_val_mask
            ]
        )[:, 1]
    )


    market_val_probs = (
        market_inner.predict_proba(
            X_market[
                inner_val_mask
            ]
        )[:, 1]
    )


    # =====================================================
    # SELECT ALPHA ON VALIDATION ONLY
    # =====================================================

    best_alpha = None
    best_alpha_auc = -np.inf


    for alpha in ALPHAS:

        probs = (

            alpha
            *
            text_val_probs

            +

            (1.0 - alpha)
            *
            market_val_probs
        )


        auc = roc_auc_score(
            y[
                inner_val_mask
            ],
            probs
        )


        if auc > best_alpha_auc:

            best_alpha_auc = auc

            best_alpha = alpha


    print(
        "Selected alpha:",
        best_alpha
    )

    print(
        "Late-fusion val AUC:",
        round(
            best_alpha_auc,
            4
        )
    )


    # =====================================================
    # FINAL OUTER-TRAIN MODELS
    # =====================================================

    text_final = make_model(
        text_c
    )

    market_final = make_model(
        market_c
    )


    text_final.fit(
        X_text[
            outer_train_raw
        ],
        y[
            outer_train_raw
        ]
    )


    market_final.fit(
        X_market[
            outer_train_raw
        ],
        y[
            outer_train_raw
        ]
    )


    # =====================================================
    # OUTER TEST PROBABILITIES
    # =====================================================

    text_probs = (
        text_final.predict_proba(
            X_text[
                outer_test_mask
            ]
        )[:, 1]
    )


    market_probs = (
        market_final.predict_proba(
            X_market[
                outer_test_mask
            ]
        )[:, 1]
    )


    equal_probs = (

        0.5
        *
        text_probs

        +

        0.5
        *
        market_probs
    )


    selected_probs = (

        best_alpha
        *
        text_probs

        +

        (1.0 - best_alpha)
        *
        market_probs
    )


    actual = y[
        outer_test_mask
    ]


    model_probs = {

        "Text":
            text_probs,

        "Market":
            market_probs,

        "LateFusion_Equal":
            equal_probs,

        "LateFusion_Selected":
            selected_probs
    }


    # =====================================================
    # METRICS
    # =====================================================

    for model_name, probs in (
        model_probs.items()
    ):

        result = metrics(
            actual,
            probs
        )


        result.update({

            "fold":
                fold_number,

            "model":
                model_name,

            "test_start":
                test_start,

            "test_end":
                test_end,

            "samples":
                len(actual),

            "text_C":
                text_c,

            "market_C":
                market_c,

            "selected_alpha":
                best_alpha
        })


        fold_results.append(
            result
        )


        print(
            f"{model_name:20s} "
            f"AUC="
            f"{result['roc_auc']:.4f}"
        )


    # =====================================================
    # STORE PREDICTIONS
    # =====================================================

    test_indices = np.where(
        outer_test_mask
    )[0]


    for i, global_idx in enumerate(
        test_indices
    ):

        prediction_records.append({

            "fold":
                fold_number,

            "row_id":
                int(
                    row_ids[
                        global_idx
                    ]
                ),

            "symbol":
                symbols[
                    global_idx
                ],

            "date":
                dates[
                    global_idx
                ],

            "actual":
                int(
                    actual[i]
                ),

            "text_prob":
                float(
                    text_probs[i]
                ),

            "market_prob":
                float(
                    market_probs[i]
                ),

            "equal_fusion_prob":
                float(
                    equal_probs[i]
                ),

            "selected_fusion_prob":
                float(
                    selected_probs[i]
                )
        })


# =========================================================
# RESULTS
# =========================================================

results_df = pd.DataFrame(
    fold_results
)

pred_df = pd.DataFrame(
    prediction_records
)


# =========================================================
# MACRO FOLD AVERAGES
# =========================================================

print("\n\n================================")
print("MACRO FOLD RESULTS")
print("================================")


macro = (

    results_df

    .groupby(
        "model"
    )[
        [
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
            "mcc"
        ]
    ]

    .mean()

    .sort_values(
        "roc_auc",
        ascending=False
    )
)


print(
    macro.to_string()
)


# =========================================================
# POOLED NON-OVERLAPPING TEST WINDOWS
# =========================================================

print("\n================================")
print("POOLED OUTER TEST RESULTS")
print("================================")


actual = (
    pred_df[
        "actual"
    ].values
)


pooled_models = {

    "Text":
        pred_df[
            "text_prob"
        ].values,

    "Market":
        pred_df[
            "market_prob"
        ].values,

    "LateFusion_Equal":
        pred_df[
            "equal_fusion_prob"
        ].values,

    "LateFusion_Selected":
        pred_df[
            "selected_fusion_prob"
        ].values
}


for name, probs in (
    pooled_models.items()
):

    result = metrics(
        actual,
        probs
    )

    print(
        f"\n{name}"
    )

    print(
        f"ROC-AUC: "
        f"{result['roc_auc']:.4f}"
    )

    print(
        f"Accuracy: "
        f"{result['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{result['balanced_accuracy']:.4f}"
    )

    print(
        f"F1: "
        f"{result['f1']:.4f}"
    )

    print(
        f"MCC: "
        f"{result['mcc']:.4f}"
    )


# =========================================================
# SAVE
# =========================================================

results_df.to_csv(
    RESULT_FILE,
    index=False
)

pred_df.to_csv(
    PREDICTION_FILE,
    index=False
)


print("\nSaved:")
print(RESULT_FILE)
print(PREDICTION_FILE)