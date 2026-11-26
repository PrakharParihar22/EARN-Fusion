from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)


# =========================================================
# LOAD DATA
# =========================================================

data = np.load(
    "data/processed/aapl_market_sequences.npz"
)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]


# =========================================================
# FLATTEN 20 x 16 INTO 320 FEATURES
# =========================================================

X_train_flat = X_train.reshape(
    X_train.shape[0],
    -1
)

X_val_flat = X_val.reshape(
    X_val.shape[0],
    -1
)

X_test_flat = X_test.reshape(
    X_test.shape[0],
    -1
)


print("\nShapes:")

print(
    "Train:",
    X_train_flat.shape
)

print(
    "Validation:",
    X_val_flat.shape
)

print(
    "Test:",
    X_test_flat.shape
)


# =========================================================
# EVALUATION
# =========================================================

def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_test,
    y_test
):

    print("\n================================")
    print(name)
    print("================================")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    mcc = matthews_corrcoef(
        y_test,
        predictions
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )


    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1       : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {auc:.4f}"
    )

    print(
        f"MCC      : {mcc:.4f}"
    )

    print("\nConfusion Matrix:")
    print(cm)


    return {
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "mcc": mcc
    }


# =========================================================
# MODEL 1 — LOGISTIC REGRESSION
# =========================================================

logistic = LogisticRegression(
    max_iter=3000,
    class_weight="balanced",
    random_state=42
)


# =========================================================
# MODEL 2 — HIST GRADIENT BOOSTING
# =========================================================

gradient_boosting = (
    HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_depth=4,
        random_state=42
    )
)


results = []


results.append(

    evaluate_model(
        "Logistic_Regression",
        logistic,
        X_train_flat,
        y_train,
        X_test_flat,
        y_test
    )
)


results.append(

    evaluate_model(
        "HistGradientBoosting",
        gradient_boosting,
        X_train_flat,
        y_train,
        X_test_flat,
        y_test
    )
)


# =========================================================
# MAJORITY BASELINE
# =========================================================

majority_prediction = np.ones(
    len(y_test),
    dtype=int
)

majority_accuracy = accuracy_score(
    y_test,
    majority_prediction
)

print("\n================================")
print("MAJORITY BASELINE")
print("================================")

print(
    f"Accuracy: {majority_accuracy:.4f}"
)


# =========================================================
# SAVE RESULTS
# =========================================================

results_dir = Path("results")

results_dir.mkdir(
    parents=True,
    exist_ok=True
)

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    results_dir /
    "aapl_classical_market_baselines.csv",
    index=False
)

print("\nSaved:")
print(
    results_dir /
    "aapl_classical_market_baselines.csv"
)