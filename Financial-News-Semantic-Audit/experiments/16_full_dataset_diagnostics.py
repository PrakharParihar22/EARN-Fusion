from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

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
    "full_dataset_diagnostic_baselines.csv"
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

assert np.array_equal(
    text["row_ids"],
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

print("\nAlignment verified.")

print("Text:", X_text.shape)
print("Market:", X_market.shape)


# =========================================================
# FLATTEN MARKET
# =========================================================

X_market_flat = X_market.reshape(
    X_market.shape[0],
    -1
)

print(
    "Flattened market:",
    X_market_flat.shape
)


# =========================================================
# SPLITS
# =========================================================

train_mask = splits == "train"
val_mask = splits == "validation"
test_mask = splits == "test"


y_train = y[train_mask]
y_val = y[val_mask]
y_test = y[test_mask]


print("\nTrain:", len(y_train))
print("Validation:", len(y_val))
print("Test:", len(y_test))


# =========================================================
# EVALUATION
# =========================================================

def evaluate(name, model, X):

    probs = model.predict_proba(
        X[test_mask]
    )[:, 1]

    preds = (
        probs >= 0.5
    ).astype(int)

    result = {
        "model": name,

        "accuracy":
            accuracy_score(
                y_test,
                preds
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_test,
                preds
            ),

        "precision":
            precision_score(
                y_test,
                preds,
                zero_division=0
            ),

        "recall":
            recall_score(
                y_test,
                preds,
                zero_division=0
            ),

        "f1":
            f1_score(
                y_test,
                preds,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                y_test,
                probs
            ),

        "mcc":
            matthews_corrcoef(
                y_test,
                preds
            ),

        "prob_min":
            probs.min(),

        "prob_max":
            probs.max(),

        "prob_mean":
            probs.mean()
    }

    print("\n================================")
    print(name)
    print("================================")

    for key, value in result.items():

        if key != "model":
            print(
                f"{key:20s}: "
                f"{value:.4f}"
            )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            preds
        )
    )

    return result


results = []


# =========================================================
# 1. MAJORITY BASELINE
# =========================================================

majority_class = int(
    pd.Series(y_train)
    .value_counts()
    .idxmax()
)

majority_preds = np.full(
    len(y_test),
    majority_class
)

print("\n================================")
print("MAJORITY BASELINE")
print("================================")

print(
    "Training majority class:",
    majority_class
)

print(
    "Test accuracy:",
    accuracy_score(
        y_test,
        majority_preds
    )
)


# =========================================================
# 2. TEXT-ONLY LOGISTIC REGRESSION
# =========================================================

text_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            C=0.01,
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        )
    )
])

text_model.fit(
    X_text[train_mask],
    y_train
)

results.append(
    evaluate(
        "FinBERT_Text_Logistic",
        text_model,
        X_text
    )
)


# =========================================================
# 3. MARKET-ONLY LOGISTIC REGRESSION
# =========================================================

market_lr = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            C=0.01,
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        )
    )
])

market_lr.fit(
    X_market_flat[train_mask],
    y_train
)

results.append(
    evaluate(
        "Market_Logistic",
        market_lr,
        X_market_flat
    )
)


# =========================================================
# 4. HIST GRADIENT BOOSTING
# =========================================================

market_hgb = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    max_depth=4,
    l2_regularization=1.0,
    random_state=42
)

market_hgb.fit(
    X_market_flat[train_mask],
    y_train
)

results.append(
    evaluate(
        "Market_HistGradientBoosting",
        market_hgb,
        X_market_flat
    )
)


# =========================================================
# SAVE
# =========================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    RESULT_FILE,
    index=False
)

print("\n================================")
print("SUMMARY")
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

print("\nSaved:")
print(RESULT_FILE)