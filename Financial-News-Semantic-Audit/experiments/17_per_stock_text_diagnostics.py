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
# SETTINGS
# =========================================================

INPUT_FILE = Path(
    "data/processed/"
    "all_stocks_finbert_embeddings_clean.npz"
)

RESULT_FILE = Path(
    "results/"
    "per_stock_finbert_diagnostics.csv"
)

PREDICTION_FILE = Path(
    "results/"
    "per_stock_finbert_test_predictions.csv"
)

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

data = np.load(INPUT_FILE)

X = data["X_text"]
y = data["y"]
symbols = data["symbols"]
splits = data["splits"]
dates = data["dates"]
row_ids = data["row_ids"]


print("\n================================")
print("DATA")
print("================================")

print("Embeddings:", X.shape)
print("Targets:", y.shape)

print(
    "Stocks:",
    len(np.unique(symbols))
)


# =========================================================
# STORAGE
# =========================================================

results = []
all_predictions = []


# =========================================================
# PROCESS EACH STOCK
# =========================================================

for symbol in sorted(
    np.unique(symbols)
):

    print("\n\n================================")
    print(symbol)
    print("================================")

    symbol_mask = (
        symbols == symbol
    )

    train_mask = (
        symbol_mask
        &
        (splits == "train")
    )

    val_mask = (
        symbol_mask
        &
        (splits == "validation")
    )

    test_mask = (
        symbol_mask
        &
        (splits == "test")
    )


    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]


    print(
        "Train:",
        len(y_train)
    )

    print(
        "Validation:",
        len(y_val)
    )

    print(
        "Test:",
        len(y_test)
    )


    # -----------------------------------------------------
    # CHECK CLASSES
    # -----------------------------------------------------

    if (
        len(np.unique(y_train)) < 2
        or
        len(np.unique(y_val)) < 2
        or
        len(np.unique(y_test)) < 2
    ):

        print(
            "Skipping because one split "
            "contains only one class."
        )

        continue


    # =====================================================
    # VALIDATION HYPERPARAMETER SELECTION
    # =====================================================

    best_c = None
    best_auc = -np.inf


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
            X_train,
            y_train
        )


        val_probs = (
            model.predict_proba(
                X_val
            )[:, 1]
        )


        val_auc = roc_auc_score(
            y_val,
            val_probs
        )


        print(
            f"C={C:<6} "
            f"Val AUC={val_auc:.4f}"
        )


        if val_auc > best_auc:

            best_auc = val_auc
            best_c = C


    print(
        "Best C:",
        best_c
    )

    print(
        "Best validation AUC:",
        round(best_auc, 4)
    )


    # =====================================================
    # REFIT USING TRAIN + VALIDATION
    # =====================================================

    X_train_val = np.concatenate(
        [
            X_train,
            X_val
        ],
        axis=0
    )

    y_train_val = np.concatenate(
        [
            y_train,
            y_val
        ],
        axis=0
    )


    final_model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                C=best_c,
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
    ])


    final_model.fit(
        X_train_val,
        y_train_val
    )


    # =====================================================
    # TEST
    # =====================================================

    probs = (
        final_model.predict_proba(
            X_test
        )[:, 1]
    )

    preds = (
        probs >= 0.5
    ).astype(int)


    accuracy = accuracy_score(
        y_test,
        preds
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            preds
        )
    )

    precision = precision_score(
        y_test,
        preds,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        preds,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        preds,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        probs
    )

    mcc = matthews_corrcoef(
        y_test,
        preds
    )


    print("\nTEST RESULTS")

    print(
        f"Accuracy          : "
        f"{accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"F1                : "
        f"{f1:.4f}"
    )

    print(
        f"ROC-AUC           : "
        f"{auc:.4f}"
    )

    print(
        f"MCC               : "
        f"{mcc:.4f}"
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            preds
        )
    )


    # =====================================================
    # RESULTS
    # =====================================================

    results.append({

        "symbol":
            symbol,

        "train_samples":
            len(y_train),

        "validation_samples":
            len(y_val),

        "test_samples":
            len(y_test),

        "best_C":
            best_c,

        "validation_auc":
            best_auc,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "roc_auc":
            auc,

        "mcc":
            mcc
    })


    # =====================================================
    # STORE TEST PREDICTIONS
    # =====================================================

    test_indices = np.where(
        test_mask
    )[0]


    for i, global_idx in enumerate(
        test_indices
    ):

        all_predictions.append({

            "row_id":
                int(
                    row_ids[
                        global_idx
                    ]
                ),

            "symbol":
                symbol,

            "date":
                dates[
                    global_idx
                ],

            "actual":
                int(
                    y_test[i]
                ),

            "prob_up":
                float(
                    probs[i]
                ),

            "predicted":
                int(
                    preds[i]
                )
        })


# =========================================================
# RESULT DATAFRAME
# =========================================================

results_df = pd.DataFrame(
    results
)


print("\n\n================================")
print("PER-STOCK SUMMARY")
print("================================")

print(
    results_df[
        [
            "symbol",
            "test_samples",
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


# =========================================================
# MACRO AVERAGE
# =========================================================

print("\n================================")
print("MACRO AVERAGES")
print("================================")

for metric in [

    "accuracy",
    "balanced_accuracy",
    "f1",
    "roc_auc",
    "mcc"

]:

    print(
        f"{metric:20s}: "
        f"{results_df[metric].mean():.4f}"
    )


# =========================================================
# POOLED TEST PERFORMANCE
# =========================================================

pred_df = pd.DataFrame(
    all_predictions
)

pooled_y = (
    pred_df["actual"]
    .values
)

pooled_probs = (
    pred_df["prob_up"]
    .values
)

pooled_preds = (
    pred_df["predicted"]
    .values
)


print("\n================================")
print("POOLED PER-STOCK TEST RESULTS")
print("================================")

print(
    "Samples:",
    len(pooled_y)
)

print(
    "Accuracy:",
    round(
        accuracy_score(
            pooled_y,
            pooled_preds
        ),
        4
    )
)

print(
    "Balanced Accuracy:",
    round(
        balanced_accuracy_score(
            pooled_y,
            pooled_preds
        ),
        4
    )
)

print(
    "F1:",
    round(
        f1_score(
            pooled_y,
            pooled_preds,
            zero_division=0
        ),
        4
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(
            pooled_y,
            pooled_probs
        ),
        4
    )
)

print(
    "MCC:",
    round(
        matthews_corrcoef(
            pooled_y,
            pooled_preds
        ),
        4
    )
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