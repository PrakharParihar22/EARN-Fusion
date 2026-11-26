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
    "linear_multimodal_fusion.csv"
)

PREDICTION_FILE = Path(
    "results/"
    "linear_multimodal_fusion_predictions.csv"
)


# =========================================================
# SETTINGS
# =========================================================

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
# LOAD
# =========================================================

text = np.load(TEXT_FILE)
market = np.load(MARKET_FILE)

X_text = text["X_text"]
X_market = market["X_market"]

y = text["y"]

splits = text["splits"]
symbols = text["symbols"]
dates = text["dates"]
row_ids = text["row_ids"]


# =========================================================
# ALIGNMENT
# =========================================================

assert np.array_equal(
    row_ids,
    market["row_ids"]
)

assert np.array_equal(
    y,
    market["y"]
)

assert np.array_equal(
    splits,
    market["splits"]
)

assert np.array_equal(
    symbols,
    market["symbols"]
)


print("\n================================")
print("ALIGNMENT VERIFIED")
print("================================")

print(
    "Text:",
    X_text.shape
)

print(
    "Market:",
    X_market.shape
)


# =========================================================
# MARKET FLATTENING
# =========================================================

X_market_flat = X_market.reshape(
    len(X_market),
    -1
)

print(
    "Market flattened:",
    X_market_flat.shape
)


# =========================================================
# CONCATENATED EARLY-FUSION FEATURES
# =========================================================

X_concat = np.concatenate(
    [
        X_text,
        X_market_flat
    ],
    axis=1
)


print(
    "Concatenated:",
    X_concat.shape
)


# =========================================================
# SPLITS
# =========================================================

train_mask = (
    splits == "train"
)

val_mask = (
    splits == "validation"
)

test_mask = (
    splits == "test"
)


print("\n================================")
print("SPLITS")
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


# =========================================================
# LR SELECTION
# =========================================================

def select_lr(
    name,
    X
):

    best_model = None
    best_c = None
    best_auc = -np.inf


    print("\n================================")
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
                    max_iter=6000,
                    random_state=42
                )
            )
        ])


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


        print(
            f"C={C:<7} "
            f"Val AUC={auc:.4f}"
        )


        if auc > best_auc:

            best_auc = auc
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
# TEXT MODEL
# =========================================================

text_model, text_c, text_val_auc = (
    select_lr(
        "TEXT MODEL",
        X_text
    )
)


# =========================================================
# MARKET MODEL
# =========================================================

market_model, market_c, market_val_auc = (
    select_lr(
        "MARKET MODEL",
        X_market_flat
    )
)


# =========================================================
# EARLY FUSION MODEL
# =========================================================

concat_model, concat_c, concat_val_auc = (
    select_lr(
        "EARLY CONCATENATION FUSION",
        X_concat
    )
)


# =========================================================
# VALIDATION PROBABILITIES
# =========================================================

text_val_probs = (
    text_model.predict_proba(
        X_text[val_mask]
    )[:, 1]
)

market_val_probs = (
    market_model.predict_proba(
        X_market_flat[val_mask]
    )[:, 1]
)


# =========================================================
# SELECT LATE-FUSION WEIGHT
# =========================================================
#
# alpha = text contribution
#
# 0.0 = market only
# 1.0 = text only
#

print("\n================================")
print("LATE FUSION WEIGHT SEARCH")
print("================================")


best_alpha = None
best_late_val_auc = -np.inf


for alpha in ALPHAS:

    combined_probs = (
        alpha
        *
        text_val_probs

        +

        (1.0 - alpha)
        *
        market_val_probs
    )


    auc = roc_auc_score(
        y[val_mask],
        combined_probs
    )


    print(
        f"alpha={alpha:.2f} "
        f"Val AUC={auc:.4f}"
    )


    if auc > best_late_val_auc:

        best_late_val_auc = auc
        best_alpha = alpha


print(
    "\nBest alpha:",
    best_alpha
)

print(
    "Text weight:",
    best_alpha
)

print(
    "Market weight:",
    1.0 - best_alpha
)

print(
    "Best late-fusion validation AUC:",
    round(
        best_late_val_auc,
        4
    )
)


# =========================================================
# GENERIC TEST EVALUATION
# =========================================================

def evaluate_probs(
    name,
    probs
):

    actual = y[
        test_mask
    ]


    preds = (
        probs >= 0.5
    ).astype(int)


    result = {

        "model":
            name,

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


    print("\n================================")
    print(name)
    print("================================")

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
        preds
    )


# =========================================================
# TEST PROBABILITIES
# =========================================================

text_test_probs = (
    text_model.predict_proba(
        X_text[test_mask]
    )[:, 1]
)


market_test_probs = (
    market_model.predict_proba(
        X_market_flat[test_mask]
    )[:, 1]
)


concat_test_probs = (
    concat_model.predict_proba(
        X_concat[test_mask]
    )[:, 1]
)


late_test_probs = (

    best_alpha
    *
    text_test_probs

    +

    (1.0 - best_alpha)
    *
    market_test_probs
)


equal_test_probs = (

    0.5
    *
    text_test_probs

    +

    0.5
    *
    market_test_probs
)


# =========================================================
# EVALUATE
# =========================================================

results = []


result, text_preds = evaluate_probs(
    "Text_Only",
    text_test_probs
)

results.append(result)


result, market_preds = evaluate_probs(
    "Market_Only",
    market_test_probs
)

results.append(result)


result, concat_preds = evaluate_probs(
    "Early_Concat_Fusion",
    concat_test_probs
)

result["best_C"] = concat_c
result["validation_auc"] = concat_val_auc

results.append(result)


result, equal_preds = evaluate_probs(
    "Late_Fusion_Equal",
    equal_test_probs
)

result["alpha"] = 0.5

results.append(result)


result, late_preds = evaluate_probs(
    "Late_Fusion_ValidationWeighted",
    late_test_probs
)

result["alpha"] = best_alpha
result["validation_auc"] = best_late_val_auc

results.append(result)


# =========================================================
# SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(
    results
)


results_df.to_csv(
    RESULT_FILE,
    index=False
)


# =========================================================
# SAVE TEST PREDICTIONS
# =========================================================

predictions_df = pd.DataFrame({

    "row_id":
        row_ids[test_mask],

    "symbol":
        symbols[test_mask],

    "date":
        dates[test_mask],

    "actual":
        y[test_mask],

    "text_prob":
        text_test_probs,

    "market_prob":
        market_test_probs,

    "early_fusion_prob":
        concat_test_probs,

    "equal_late_prob":
        equal_test_probs,

    "weighted_late_prob":
        late_test_probs,

    "weighted_late_pred":
        late_preds
})


predictions_df.to_csv(
    PREDICTION_FILE,
    index=False
)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n\n================================")
print("FINAL MULTIMODAL COMPARISON")
print("================================")


print(
    results_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
            "mcc"
        ]
    ].to_string(
        index=False
    )
)


print("\nBest late-fusion alpha:")
print(best_alpha)

print("\nSaved:")
print(RESULT_FILE)
print(PREDICTION_FILE)