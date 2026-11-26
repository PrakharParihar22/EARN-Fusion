from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    confusion_matrix
)


# =========================================================
# SETTINGS
# =========================================================

EMBEDDING_FILE = Path(
    "data/processed/aapl_finbert_embeddings.npz"
)

NEWS_FILE = Path(
    "data/processed/aapl_nextday_research.csv"
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD DATA
# =========================================================

embedding_data = np.load(
    EMBEDDING_FILE
)

X_embedding = embedding_data["X"]
y = embedding_data["y"]
embedding_dates = embedding_data["dates"]

news_df = pd.read_csv(
    NEWS_FILE
)

news_df["date"] = pd.to_datetime(
    news_df["date"]
)

news_df = news_df.sort_values(
    "date"
).reset_index(drop=True)

news_dates = np.array(
    news_df["date"],
    dtype="datetime64[ns]"
)


# =========================================================
# VERIFY ALIGNMENT
# =========================================================

assert len(news_df) == len(X_embedding)

assert np.array_equal(
    embedding_dates,
    news_dates
)

assert np.array_equal(
    y,
    news_df["nextday_target"].values
)

print("\nData alignment verified.")

print("\nTotal samples:")
print(len(y))

print("\nDate range:")
print(
    news_df["date"].min(),
    "to",
    news_df["date"].max()
)

print("\nOverall target distribution:")
print(
    pd.Series(y)
    .value_counts()
    .sort_index()
)


# =========================================================
# SENTIMENT FEATURES
# =========================================================

X_sentiment = news_df[
    [
        "positive_score",
        "neutral_score",
        "negative_score"
    ]
].values.astype(
    np.float32
)


# =========================================================
# CHRONOLOGICAL SPLIT
# =========================================================

n = len(y)

train_end = int(
    n * 0.70
)

val_end = int(
    n * 0.85
)

train_idx = np.arange(
    0,
    train_end
)

val_idx = np.arange(
    train_end,
    val_end
)

test_idx = np.arange(
    val_end,
    n
)


def show_split(name, idx):

    print(
        f"\n{name}: {len(idx)} samples"
    )

    print(
        news_df.iloc[idx[0]]["date"],
        "to",
        news_df.iloc[idx[-1]]["date"]
    )

    print(
        "Target distribution:"
    )

    print(
        pd.Series(y[idx])
        .value_counts()
        .sort_index()
    )


print("\n================================")
print("CHRONOLOGICAL SPLIT")
print("================================")

show_split(
    "Train",
    train_idx
)

show_split(
    "Validation",
    val_idx
)

show_split(
    "Test",
    test_idx
)


# =========================================================
# METRIC FUNCTION
# =========================================================

def evaluate(
    name,
    model,
    X,
    y,
    idx
):

    actual = y[idx]

    predicted = model.predict(
        X[idx]
    )

    probabilities = model.predict_proba(
        X[idx]
    )[:, 1]

    accuracy = accuracy_score(
        actual,
        predicted
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            actual,
            predicted
        )
    )

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    mcc = matthews_corrcoef(
        actual,
        predicted
    )

    if len(
        np.unique(actual)
    ) > 1:

        auc = roc_auc_score(
            actual,
            probabilities
        )

    else:

        auc = np.nan

    cm = confusion_matrix(
        actual,
        predicted
    )

    print("\n================================")
    print(name)
    print("================================")

    print(
        f"Accuracy          : {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : {balanced_accuracy:.4f}"
    )

    print(
        f"Precision         : {precision:.4f}"
    )

    print(
        f"Recall            : {recall:.4f}"
    )

    print(
        f"F1                : {f1:.4f}"
    )

    print(
        f"ROC-AUC           : {auc:.4f}"
    )

    print(
        f"MCC               : {mcc:.4f}"
    )

    print("\nConfusion Matrix:")
    print(cm)

    return {
        "model": name,
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "mcc": mcc
    }


# =========================================================
# HYPERPARAMETER SELECTION
# =========================================================
#
# Choose C using VALIDATION ONLY.
#

C_VALUES = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0
]


def select_model(
    X,
    model_name
):

    best_model = None
    best_c = None
    best_auc = -np.inf

    print(
        f"\nSelecting C for {model_name}"
    )

    for C in C_VALUES:

        pipeline = Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ])

        pipeline.fit(
            X[train_idx],
            y[train_idx]
        )

        val_probs = (
            pipeline
            .predict_proba(
                X[val_idx]
            )[:, 1]
        )

        if len(
            np.unique(
                y[val_idx]
            )
        ) > 1:

            val_auc = (
                roc_auc_score(
                    y[val_idx],
                    val_probs
                )
            )

        else:

            val_auc = 0.5

        print(
            f"C={C:<6} "
            f"Validation AUC={val_auc:.4f}"
        )

        if val_auc > best_auc:

            best_auc = val_auc
            best_c = C
            best_model = pipeline


    print(
        f"\nBest C for {model_name}:",
        best_c
    )

    print(
        "Best validation AUC:",
        round(best_auc, 4)
    )

    return (
        best_model,
        best_c,
        best_auc
    )


# =========================================================
# MODEL N1 — SENTIMENT ONLY
# =========================================================

sentiment_model, sentiment_c, sentiment_val_auc = (
    select_model(
        X_sentiment,
        "FinBERT_Sentiment"
    )
)


# =========================================================
# MODEL N2 — FULL FINBERT EMBEDDING
# =========================================================

embedding_model, embedding_c, embedding_val_auc = (
    select_model(
        X_embedding,
        "FinBERT_Embedding"
    )
)


# =========================================================
# TEST EVALUATION
# =========================================================

results = []


results.append(
    evaluate(
        "FinBERT_Sentiment",
        sentiment_model,
        X_sentiment,
        y,
        test_idx
    )
)


results.append(
    evaluate(
        "FinBERT_Embedding",
        embedding_model,
        X_embedding,
        y,
        test_idx
    )
)


# =========================================================
# MAJORITY TEST BASELINE
# =========================================================

test_y = y[test_idx]

majority_class = (
    pd.Series(
        y[train_idx]
    )
    .value_counts()
    .idxmax()
)

majority_predictions = np.full(
    len(test_y),
    majority_class
)

majority_accuracy = accuracy_score(
    test_y,
    majority_predictions
)

print("\n================================")
print("NEWS TEST MAJORITY BASELINE")
print("================================")

print(
    "Majority class:",
    majority_class
)

print(
    f"Accuracy: {majority_accuracy:.4f}"
)


# =========================================================
# SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(
    results
)

results_df[
    "best_C"
] = [
    sentiment_c,
    embedding_c
]

results_df[
    "validation_auc"
] = [
    sentiment_val_auc,
    embedding_val_auc
]

results_df.to_csv(
    RESULTS_DIR /
    "aapl_finbert_baselines.csv",
    index=False
)


# =========================================================
# SAVE TEST PREDICTIONS
# =========================================================

sent_probs = (
    sentiment_model
    .predict_proba(
        X_sentiment[test_idx]
    )[:, 1]
)

embed_probs = (
    embedding_model
    .predict_proba(
        X_embedding[test_idx]
    )[:, 1]
)

prediction_df = pd.DataFrame({

    "date":
        news_df.iloc[test_idx][
            "date"
        ].values,

    "headline":
        news_df.iloc[test_idx][
            "representative_headline"
        ].values,

    "actual":
        y[test_idx],

    "sentiment_prob_up":
        sent_probs,

    "embedding_prob_up":
        embed_probs
})

prediction_df.to_csv(
    RESULTS_DIR /
    "aapl_finbert_test_predictions.csv",
    index=False
)


print("\nSaved:")
print(
    RESULTS_DIR /
    "aapl_finbert_baselines.csv"
)

print(
    RESULTS_DIR /
    "aapl_finbert_test_predictions.csv"
)

print("\nDone.")