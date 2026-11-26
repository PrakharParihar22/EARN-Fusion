
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    roc_auc_score, f1_score, confusion_matrix
)
import joblib

OUT = Path("outputs/step31")
OUT.mkdir(parents=True, exist_ok=True)

# Load previously prepared data
events = pd.read_csv(
    "outputs/step26/post_earnings_targets_PRELIMINARY.csv"
)

prices = pd.read_csv(
    "outputs/step23/split_corrected_prices_PRELIMINARY.csv",
    low_memory=False
)

events["entry_date"] = pd.to_datetime(events["entry_date"])
events["exit_date"] = pd.to_datetime(events["exit_date"])
prices["date"] = pd.to_datetime(prices["date"])

prices = prices.sort_values(["symbol", "date"]).copy()

# Construct market-only features.
# Every rolling feature includes information only
# through the entry-date closing price.
g = prices.groupby("symbol")

prices["return_1d"] = prices["split_corrected_return"]

for window in [3, 5, 10, 20]:
    prices[f"momentum_{window}d"] = (
        g["split_corrected_return"]
        .transform(lambda s: (1 + s).rolling(
            window, min_periods=window
        ).apply(np.prod, raw=True) - 1)
    )

    prices[f"volatility_{window}d"] = (
        g["split_corrected_return"]
        .transform(lambda s: s.rolling(
            window, min_periods=window
        ).std())
    )

FEATURES = (
    ["return_1d"]
    + [f"momentum_{w}d" for w in [3, 5, 10, 20]]
    + [f"volatility_{w}d" for w in [3, 5, 10, 20]]
)

# Match features to prediction entry time.
feature_table = prices[
    ["symbol", "date"] + FEATURES
].rename(columns={"date": "entry_date"})

data = events.merge(
    feature_table,
    on=["symbol", "entry_date"],
    how="left",
    validate="many_to_one"
)

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(
    subset=FEATURES + ["post_event_direction"]
).copy()

data["post_event_direction"] = (
    data["post_event_direction"].astype(int)
)

# Preserve original chronological assignments.
train = data[data["split"] == "train"].copy()
val = data[data["split"] == "validation"].copy()
test = data[data["split"] == "test"].copy()

assert len(train) and len(val) and len(test)

# Confirm chronological target boundaries.
assert train["exit_date"].max() < val["entry_date"].min()
assert val["exit_date"].max() < test["entry_date"].min()

X_train = train[FEATURES]
y_train = train["post_event_direction"]

model = Pipeline([
    ("scale", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train, y_train)

results = []

def evaluate(name, fitted_model, split_name, subset):
    X = subset[FEATURES]
    y = subset["post_event_direction"]

    probability = fitted_model.predict_proba(X)[:, 1]
    prediction = (probability >= 0.5).astype(int)

    cm = confusion_matrix(y, prediction, labels=[0, 1])

    result = {
        "model": name,
        "split": split_name,
        "n": len(subset),
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(
            y, prediction
        ),
        "f1": f1_score(
            y, prediction, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y, probability)
            if y.nunique() == 2 else np.nan
        ),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }

    results.append(result)

for name, fitted in [
    ("Logistic_Market", model),
    ("Dummy_Prior", dummy)
]:
    for split_name, subset in [
        ("train", train),
        ("validation", val),
        ("test", test)
    ]:
        evaluate(name, fitted, split_name, subset)

report = pd.DataFrame(results)

print("\n=== STEP 31: MARKET-ONLY BASELINE ===")

print("\n=== SAMPLE COUNTS ===")
print(data["split"].value_counts().to_string())

print("\n=== MODEL PERFORMANCE ===")
print(report.round(4).to_string(index=False))

print("\n=== FEATURES ===")
print(FEATURES)

print("\n=== EXPERIMENT STATUS ===")
print("Market-only exploratory benchmark")
print("No earnings or text information used")
print("Close-based entry is an idealized convention")
print("Not a validated executable trading strategy")

report.to_csv(
    OUT / "market_baseline_metrics.csv",
    index=False
)

data.to_csv(
    OUT / "market_features_PRELIMINARY.csv",
    index=False
)

joblib.dump(
    model,
    OUT / "market_logistic_model.joblib"
)

print("\nSaved outputs to:", OUT.resolve())
