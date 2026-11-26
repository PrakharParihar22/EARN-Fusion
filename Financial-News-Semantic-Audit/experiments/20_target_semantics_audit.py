from pathlib import Path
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
    matthews_corrcoef,
    confusion_matrix
)


# =========================================================
# PATHS
# =========================================================

RAW_DIR = Path("data/raw")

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
    "target_semantics_audit.csv"
)


C_VALUES = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0
]


# =========================================================
# LOAD MASTER
# =========================================================

master = pd.read_csv(MASTER_FILE)

master["date"] = pd.to_datetime(
    master["date"]
)

master = master.sort_values(
    "row_id"
).reset_index(drop=True)


# =========================================================
# LOAD EMBEDDINGS / MARKET
# =========================================================

text = np.load(TEXT_FILE)
market = np.load(MARKET_FILE)

X_text = text["X_text"]
X_market = market["X_market"]

y_next = text["y"]
splits = text["splits"]
symbols = text["symbols"]
row_ids = text["row_ids"]


# =========================================================
# ALIGNMENT
# =========================================================

assert np.array_equal(
    row_ids,
    market["row_ids"]
)

assert np.array_equal(
    y_next,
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

assert np.array_equal(
    master["row_id"].values,
    row_ids
)

print("\n================================")
print("ALIGNMENT VERIFIED")
print("================================")

print("Rows:", len(master))
print("Text:", X_text.shape)
print("Market:", X_market.shape)


# =========================================================
# CONSTRUCT PUBLIC-CODE-STYLE TARGET
# =========================================================

author_target = np.full(
    len(master),
    -1,
    dtype=np.int64
)


for symbol in sorted(
    master["symbol"].unique()
):

    print("\nReading:", symbol)

    stock_dir = (
        RAW_DIR /
        symbol
    )

    files = list(
        stock_dir.rglob(
            "stocks_ts_*.csv"
        )
    )

    if not files:

        raise FileNotFoundError(
            f"{symbol}: market file missing"
        )

    raw = pd.read_csv(
        files[0]
    )

    raw["date"] = pd.to_datetime(
        raw["date"],
        errors="coerce"
    )


    # -----------------------------------------
    # Exact public-repo target definition
    # close - PrevDayClose > 0
    # -----------------------------------------

    if "PrevDayClose" in raw.columns:

        raw["author_target"] = (
            (
                raw["close"]
                -
                raw["PrevDayClose"]
            )
            > 0
        ).astype(int)

    else:

        # Fallback only if the column is absent
        raw = raw.sort_values(
            "date"
        ).reset_index(drop=True)

        raw["prev_close_fallback"] = (
            raw["close"].shift(1)
        )

        raw["author_target"] = (
            (
                raw["close"]
                -
                raw["prev_close_fallback"]
            )
            > 0
        ).astype(int)


    target_map = dict(
        zip(
            raw["date"],
            raw["author_target"]
        )
    )


    symbol_indices = np.where(
        symbols == symbol
    )[0]


    for idx in symbol_indices:

        date = pd.Timestamp(
            master.iloc[idx]["date"]
        )

        if date not in target_map:

            raise RuntimeError(
                f"{symbol}: missing date {date}"
            )

        author_target[idx] = int(
            target_map[date]
        )


assert np.all(
    author_target >= 0
)


# =========================================================
# TARGET COMPARISON
# =========================================================

agreement = np.mean(
    author_target
    ==
    y_next
)


print("\n================================")
print("TARGET SEMANTICS")
print("================================")

print(
    "Next-day target distribution:"
)

print(
    pd.Series(y_next)
    .value_counts()
    .sort_index()
)


print(
    "\nPublic-code-style target distribution:"
)

print(
    pd.Series(author_target)
    .value_counts()
    .sort_index()
)


print(
    "\nTarget agreement:",
    round(
        agreement,
        4
    )
)


# =========================================================
# FLATTEN MARKET
# =========================================================

X_market_flat = X_market.reshape(
    X_market.shape[0],
    -1
)


# =========================================================
# MASKS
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


# =========================================================
# MODEL SELECTION + EVALUATION
# =========================================================

def run_experiment(
    model_name,
    X,
    y
):

    best_model = None
    best_c = None
    best_val_auc = -np.inf


    print("\n\n================================")
    print(model_name)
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


        if val_auc > best_val_auc:

            best_val_auc = val_auc
            best_c = C
            best_model = model


    # -----------------------------------------
    # TEST
    # -----------------------------------------

    probs = (
        best_model.predict_proba(
            X[test_mask]
        )[:, 1]
    )

    preds = (
        probs >= 0.5
    ).astype(int)

    actual = y[test_mask]


    accuracy = accuracy_score(
        actual,
        preds
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            actual,
            preds
        )
    )

    f1 = f1_score(
        actual,
        preds,
        zero_division=0
    )

    auc = roc_auc_score(
        actual,
        probs
    )

    mcc = matthews_corrcoef(
        actual,
        preds
    )


    print(
        "\nBest C:",
        best_c
    )

    print(
        "Best validation AUC:",
        round(
            best_val_auc,
            4
        )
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

    print(
        "\nConfusion Matrix:"
    )

    print(
        confusion_matrix(
            actual,
            preds
        )
    )


    return {

        "model":
            model_name,

        "best_C":
            best_c,

        "validation_auc":
            best_val_auc,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "f1":
            f1,

        "roc_auc":
            auc,

        "mcc":
            mcc
    }


# =========================================================
# FOUR CONTROL EXPERIMENTS
# =========================================================

results = []


results.append(

    run_experiment(

        "Text_TrueNextDay",

        X_text,

        y_next
    )
)


results.append(

    run_experiment(

        "Text_PublicCodeTarget",

        X_text,

        author_target
    )
)


results.append(

    run_experiment(

        "Market_TrueNextDay",

        X_market_flat,

        y_next
    )
)


results.append(

    run_experiment(

        "Market_PublicCodeTarget",

        X_market_flat,

        author_target
    )
)


# =========================================================
# SAVE
# =========================================================

results_df = pd.DataFrame(
    results
)


results_df[
    "target_agreement"
] = agreement


results_df.to_csv(
    RESULT_FILE,
    index=False
)


print("\n\n================================")
print("FINAL TARGET AUDIT")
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
    ].to_string(
        index=False
    )
)


print("\nSaved:")
print(RESULT_FILE)