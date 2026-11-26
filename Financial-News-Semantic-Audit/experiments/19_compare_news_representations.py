from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)


# =========================================================
# FILES
# =========================================================

REP_FILE = Path(
    "data/processed/"
    "all_stocks_finbert_embeddings_clean.npz"
)

DAILY_FILE = Path(
    "data/processed/"
    "all_stocks_daily_news_embeddings.npz"
)

RESULT_FILE = Path(
    "results/"
    "news_representation_comparison.csv"
)

PREDICTION_FILE = Path(
    "results/"
    "news_representation_test_predictions.csv"
)


# =========================================================
# SETTINGS
# =========================================================

C_VALUES = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0
]


# =========================================================
# LOAD DATA
# =========================================================

rep = np.load(
    REP_FILE
)

daily = np.load(
    DAILY_FILE
)


X_rep = rep[
    "X_text"
]

X_mean = daily[
    "X_mean"
]

X_weighted = daily[
    "X_weighted"
]

valid_mask = daily[
    "valid_mask"
].astype(bool)


y = rep[
    "y"
]

splits = rep[
    "splits"
]

symbols = rep[
    "symbols"
]

dates = rep[
    "dates"
]

row_ids = rep[
    "row_ids"
]


# =========================================================
# ALIGNMENT CHECK
# =========================================================

assert np.array_equal(
    rep["row_ids"],
    daily["row_ids"]
)

assert np.array_equal(
    rep["y"],
    daily["y"]
)

assert np.array_equal(
    rep["symbols"],
    daily["symbols"]
)

assert np.array_equal(
    rep["splits"],
    daily["splits"]
)


print("\n================================")
print("ALIGNMENT VERIFIED")
print("================================")

print(
    "Representative:",
    X_rep.shape
)

print(
    "All-news mean:",
    X_mean.shape
)

print(
    "All-news weighted:",
    X_weighted.shape
)

print(
    "Usable rows:",
    valid_mask.sum()
)

print(
    "Excluded rows:",
    (~valid_mask).sum()
)


# =========================================================
# COMMON SPLIT MASKS
# =========================================================

train_mask = (
    (splits == "train")
    &
    valid_mask
)

val_mask = (
    (splits == "validation")
    &
    valid_mask
)

test_mask = (
    (splits == "test")
    &
    valid_mask
)


print("\n================================")
print("COMMON DATA SPLITS")
print("================================")

print(
    "Train:",
    train_mask.sum()
)

print(
    "Validation:",
    val_mask.sum()
)

print(
    "Test:",
    test_mask.sum()
)


print("\nTarget distributions:")

for name, mask in [

    ("TRAIN", train_mask),

    ("VALIDATION", val_mask),

    ("TEST", test_mask)

]:

    print(
        f"\n{name}"
    )

    print(
        pd.Series(
            y[mask]
        )
        .value_counts()
        .sort_index()
    )


# =========================================================
# MODEL SELECTION
# =========================================================

def train_and_select(
    name,
    X
):

    best_c = None
    best_auc = -np.inf

    best_model = None


    print("\n\n================================")
    print(name)
    print("================================")


    for C in C_VALUES:

        model = Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=42
                )
            )
        ])


        model.fit(
            X[train_mask],
            y[train_mask]
        )


        val_probs = (
            model.predict_proba(
                X[val_mask]
            )[:, 1]
        )


        val_auc = roc_auc_score(
            y[val_mask],
            val_probs
        )


        print(
            f"C={C:<6} "
            f"Validation AUC={val_auc:.4f}"
        )


        if val_auc > best_auc:

            best_auc = val_auc

            best_c = C

            best_model = model


    print(
        "\nBest C:",
        best_c
    )

    print(
        "Best validation AUC:",
        round(
            best_auc,
            4
        )
    )


    return (
        best_model,
        best_c,
        best_auc
    )


# =========================================================
# TEST EVALUATION
# =========================================================

def evaluate(
    name,
    model,
    X,
    best_c,
    val_auc
):


    probs = (
        model.predict_proba(
            X[test_mask]
        )[:, 1]
    )


    preds = (
        probs >= 0.5
    ).astype(int)


    actual = (
        y[test_mask]
    )


    result = {

        "model":
            name,

        "best_C":
            best_c,

        "validation_auc":
            val_auc,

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

        "precision":
            precision_score(
                actual,
                preds,
                zero_division=0
            ),

        "recall":
            recall_score(
                actual,
                preds,
                zero_division=0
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
            ),

        "prob_mean":
            probs.mean(),

        "prob_std":
            probs.std()
    }


    print("\n--------------------------------")
    print("TEST RESULTS")
    print("--------------------------------")

    print(
        f"Accuracy          : "
        f"{result['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{result['balanced_accuracy']:.4f}"
    )

    print(
        f"Precision         : "
        f"{result['precision']:.4f}"
    )

    print(
        f"Recall            : "
        f"{result['recall']:.4f}"
    )

    print(
        f"F1                : "
        f"{result['f1']:.4f}"
    )

    print(
        f"ROC-AUC           : "
        f"{result['roc_auc']:.4f}"
    )

    print(
        f"MCC               : "
        f"{result['mcc']:.4f}"
    )


    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            actual,
            preds
        )
    )


    return (
        result,
        probs,
        preds
    )


# =========================================================
# RUN THREE REPRESENTATIONS
# =========================================================

representations = {

    "Representative_Headline":
        X_rep,

    "All_News_Mean":
        X_mean,

    "All_News_Weighted":
        X_weighted
}


results = []

prediction_data = {

    "row_id":
        row_ids[test_mask],

    "symbol":
        symbols[test_mask],

    "date":
        dates[test_mask],

    "actual":
        y[test_mask]
}


for name, X in (
    representations.items()
):


    model, best_c, val_auc = (
        train_and_select(
            name,
            X
        )
    )


    result, probs, preds = (
        evaluate(
            name,
            model,
            X,
            best_c,
            val_auc
        )
    )


    results.append(
        result
    )


    prediction_data[
        f"{name}_prob"
    ] = probs


    prediction_data[
        f"{name}_pred"
    ] = preds


# =========================================================
# SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(
    results
)

pred_df = pd.DataFrame(
    prediction_data
)


results_df.to_csv(
    RESULT_FILE,
    index=False
)

pred_df.to_csv(
    PREDICTION_FILE,
    index=False
)


print("\n\n================================")
print("FINAL COMPARISON")
print("================================")

print(
    results_df[
        [
            "model",
            "best_C",
            "validation_auc",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
            "mcc"
        ]
    ]
    .to_string(
        index=False
    )
)


print("\nSaved:")
print(RESULT_FILE)
print(PREDICTION_FILE)