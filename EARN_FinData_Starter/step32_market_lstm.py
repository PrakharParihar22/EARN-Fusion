
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, roc_auc_score, confusion_matrix
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT = Path("outputs/step32")
OUT.mkdir(parents=True, exist_ok=True)

LOOKBACK = 20
MAX_EPOCHS = 80
PATIENCE = 10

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

stock_data = {
    symbol: group.sort_values("date").reset_index(drop=True)
    for symbol, group in prices.groupby("symbol")
}

X, y, splits, metadata = [], [], [], []
rejected = []

for _, event in events.iterrows():
    symbol = event["symbol"]
    entry_date = event["entry_date"]
    stock = stock_data.get(symbol)

    if stock is None:
        rejected.append("Missing company")
        continue

    indices = stock.index[stock["date"] == entry_date]

    if len(indices) != 1:
        rejected.append("Missing entry date")
        continue

    idx = int(indices[0])
    start = idx - LOOKBACK + 1

    if start < 0:
        rejected.append("Insufficient history")
        continue

    window = stock.iloc[start:idx + 1].copy()
    returns = window["split_corrected_return"].to_numpy(
        dtype=float
    )

    if not np.isfinite(returns).all():
        rejected.append("Non-finite return")
        continue

    # Quarantine unverified extreme moves in the
    # input history instead of automatically clipping them.
    if np.any(np.abs(returns) > 0.30):
        rejected.append("Extreme history")
        continue

    gaps = window["date"].diff().dt.days.dropna()
    if (gaps > 5).any():
        rejected.append("Unusual trading gap")
        continue

    if not (
        event["exit_date"] > entry_date
    ):
        rejected.append("Invalid target timing")
        continue

    X.append(returns.reshape(LOOKBACK, 1))
    y.append(int(event["post_event_direction"]))
    splits.append(event["split"])

    metadata.append({
        "symbol": symbol,
        "entry_date": entry_date,
        "exit_date": event["exit_date"],
        "split": event["split"]
    })

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int64)
splits = np.asarray(splits)

if len(X) == 0:
    raise ValueError("No valid market sequences")

train_mask = splits == "train"
val_mask = splits == "validation"
test_mask = splits == "test"

if not all([
    train_mask.sum(), val_mask.sum(), test_mask.sum()
]):
    raise ValueError("At least one split is empty")

# Fit scaler exclusively on training observations.
scaler = StandardScaler()

scaler.fit(X[train_mask].reshape(-1, 1))

X_scaled = scaler.transform(
    X.reshape(-1, 1)
).reshape(X.shape).astype(np.float32)

def tensor_data(mask):
    return (
        torch.tensor(X_scaled[mask]),
        torch.tensor(y[mask], dtype=torch.float32)
    )

Xtr, ytr = tensor_data(train_mask)
Xval, yval = tensor_data(val_mask)
Xte, yte = tensor_data(test_mask)

class MarketLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=32,
            batch_first=True
        )
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        h = self.dropout(hidden[-1])
        return self.output(h).squeeze(-1)

model = MarketLSTM()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)
loss_fn = nn.BCEWithLogitsLoss()

best_loss = float("inf")
best_weights = None
wait = 0

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()

    permutation = torch.randperm(len(Xtr))
    running_loss = []

    for batch_idx in permutation.split(64):
        optimizer.zero_grad()
        logits = model(Xtr[batch_idx])
        loss = loss_fn(logits, ytr[batch_idx])
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()
        running_loss.append(loss.item())

    model.eval()
    with torch.no_grad():
        validation_loss = loss_fn(
            model(Xval), yval
        ).item()

    if validation_loss < best_loss - 1e-5:
        best_loss = validation_loss
        best_weights = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
        }
        best_epoch = epoch
        wait = 0
    else:
        wait += 1

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"Epoch {epoch:03d} | "
            f"Train loss {np.mean(running_loss):.4f} | "
            f"Val loss {validation_loss:.4f}"
        )

    if wait >= PATIENCE:
        print("Early stopping activated.")
        break

model.load_state_dict(best_weights)
model.eval()

def evaluate(name, Xset, yset):
    with torch.no_grad():
        probabilities = torch.sigmoid(
            model(Xset)
        ).numpy()

    predictions = (probabilities >= 0.5).astype(int)
    actual = yset.numpy().astype(int)

    cm = confusion_matrix(
        actual, predictions, labels=[0, 1]
    )

    return {
        "split": name,
        "n": len(actual),
        "accuracy": accuracy_score(
            actual, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "f1": f1_score(
            actual, predictions, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(actual, probabilities)
            if len(np.unique(actual)) == 2
            else np.nan
        ),
        "tn": cm[0, 0],
        "fp": cm[0, 1],
        "fn": cm[1, 0],
        "tp": cm[1, 1]
    }

results = pd.DataFrame([
    evaluate("train", Xtr, ytr),
    evaluate("validation", Xval, yval),
    evaluate("test", Xte, yte)
])

print("\n=== STEP 32: MARKET LSTM ===")
print("Initial events:", len(events))
print("Valid sequences:", len(X))
print("Rejected:", len(rejected))
print("Best epoch:", best_epoch)

print("\n=== REJECTION REASONS ===")
print(pd.Series(rejected).value_counts().to_string()
      if rejected else "None")

print("\n=== PERFORMANCE ===")
print(results.round(4).to_string(index=False))

print("\n=== CLASS BALANCE ===")
for name, mask in [
    ("train", train_mask),
    ("validation", val_mask),
    ("test", test_mask)
]:
    labels = y[mask]
    print(
        name,
        "n =", len(labels),
        "up =", int(labels.sum()),
        "down =", int((labels == 0).sum())
    )

results.to_csv(
    OUT / "market_lstm_metrics.csv", index=False
)

pd.DataFrame(metadata).to_csv(
    OUT / "sequence_metadata.csv", index=False
)

torch.save({
    "model_state": model.state_dict(),
    "scaler_mean": scaler.mean_,
    "scaler_scale": scaler.scale_,
    "lookback": LOOKBACK,
    "best_epoch": best_epoch
}, OUT / "market_lstm_checkpoint.pt")

print("\nSaved outputs:", OUT.resolve())
print("Status: exploratory market-only experiment")
