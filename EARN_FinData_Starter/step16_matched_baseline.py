
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, roc_auc_score, confusion_matrix
)

OUT = Path("outputs/step16")
OUT.mkdir(parents=True, exist_ok=True)

# Step 14 market features
features = pd.read_csv(
    "outputs/step14/market_features_PRELIMINARY.csv"
)

# Exact observations retained by Step 15
metadata = pd.read_csv(
    "outputs/step15/sequence_metadata.csv"
)

KEY = ["symbol", "entry_date", "exit_date", "split"]

for table in [features, metadata]:
    for col in ["entry_date", "exit_date"]:
        table[col] = pd.to_datetime(
            table[col], errors="raise"
        ).dt.normalize()

    table["symbol"] = (
        table["symbol"].astype(str).str.upper()
    )

if features.duplicated(KEY).any():
    raise ValueError("Duplicate rows in Step 14 features")

if metadata.duplicated(KEY).any():
    raise ValueError("Duplicate rows in Step 15 metadata")

FEATURES = (
    ["return_1d"]
    + [f"momentum_{w}d" for w in [3, 5, 10, 20]]
    + [f"volatility_{w}d" for w in [3, 5, 10, 20]]
)

# Inner join deliberately limits the experiment
# to the rows used by the LSTM.
data = metadata.merge(
    features[KEY + FEATURES + ["post_event_direction"]],
    on=KEY,
    how="left",
    validate="one_to_one",
    indicator=True
)

if (data["_merge"] != "both").any():
    raise ValueError(
        "Some Step 15 sequences lack Step 14 features"
    )

if data[FEATURES + ["post_event_direction"]].isna().any().any():
    raise ValueError("Missing market features or labels")

if not np.isfinite(data[FEATURES].to_numpy()).all():
    raise ValueError("Non-finite features")

train = data[data["split"] == "train"].copy()
val = data[data["split"] == "validation"].copy()
test = data[data["split"] == "test"].copy()

assert (len(train), len(val), len(test)) == (942, 185, 195)

assert train["exit_date"].max() < val["entry_date"].min()
assert val["exit_date"].max() < test["entry_date"].min()

X_train = train[FEATURES]
y_train = train["post_event_direction"].astype(int)

models = {
    "Logistic_Matched": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),
    "Dummy_Matched": DummyClassifier(
        strategy="prior"
    )
}

rows = []
predictions = []

for model_name, model in models.items():
    model.fit(X_train, y_train)

    for split_name, subset in [
        ("train", train),
        ("validation", val),
        ("test", test)
    ]:
        X = subset[FEATURES]
        y = subset["post_event_direction"].astype(int)

        prob = model.predict_proba(X)[:, 1]
        pred = (prob >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "model": model_name,
            "split": split_name,
            "n": len(subset),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(
                y, pred
            ),
            "f1": f1_score(
                y, pred, zero_division=0
            ),
            "roc_auc": (
                roc_auc_score(y, prob)
                if y.nunique() == 2 else np.nan
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        })

        saved = subset[KEY].copy()
        saved["model"] = model_name
        saved["actual"] = y.to_numpy()
        saved["probability_up"] = prob
        saved["predicted"] = pred
        predictions.append(saved)

report = pd.DataFrame(rows)

print("\n=== STEP 16: MATCHED BASELINE ===")
print("\n=== IDENTICAL SAMPLE COUNTS ===")
print(data["split"].value_counts().to_string())

print("\n=== MATCHED PERFORMANCE ===")
print(report.round(4).to_string(index=False))

print("\n=== PREVIOUS LSTM TEST RESULTS ===")
print("LSTM test n: 195")
print("LSTM accuracy: 0.5077")
print("LSTM balanced accuracy: 0.4464")
print("LSTM F1: 0.0943")
print("LSTM ROC-AUC: 0.4314")

report.to_csv(
    OUT / "matched_baseline_metrics.csv",
    index=False
)

pd.concat(
    predictions, ignore_index=True
).to_csv(
    OUT / "matched_baseline_predictions.csv",
    index=False
)

data[KEY].to_csv(
    OUT / "matched_sample_manifest.csv",
    index=False
)

print("\nSaved results in:", OUT.resolve())
print("No EPS or financial news features used.")
print("Exploratory evaluation only.")
