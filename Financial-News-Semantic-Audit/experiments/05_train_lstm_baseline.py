from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)

import sys

# Allow imports from project root
sys.path.append(str(Path.cwd()))

from src.models.lstm_baseline import LSTMBaseline


# =========================================================
# SETTINGS
# =========================================================

SEED = 42
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 8


# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:")
print(device)


# =========================================================
# LOAD DATA
# =========================================================

data_path = Path(
    "data/processed/aapl_market_sequences.npz"
)

data = np.load(data_path)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

dates_test = data["dates_test"]


print("\n================================")
print("DATA")
print("================================")

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# =========================================================
# TORCH DATASETS
# =========================================================

X_train_t = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train_t = torch.tensor(
    y_train,
    dtype=torch.float32
)

X_val_t = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val_t = torch.tensor(
    y_val,
    dtype=torch.float32
)

X_test_t = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test_t = torch.tensor(
    y_test,
    dtype=torch.float32
)


train_dataset = TensorDataset(
    X_train_t,
    y_train_t
)

val_dataset = TensorDataset(
    X_val_t,
    y_val_t
)

test_dataset = TensorDataset(
    X_test_t,
    y_test_t
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =========================================================
# MODEL
# =========================================================

model = LSTMBaseline(
    input_size=X_train.shape[2],
    hidden_size=64,
    num_layers=1,
    dropout=0.0
)

model = model.to(device)


# =========================================================
# LOSS / OPTIMIZER
# =========================================================

negative = np.sum(y_train == 0)
positive = np.sum(y_train == 1)

pos_weight = torch.tensor(
    [negative / positive],
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

print("Positive class weight:", pos_weight.item())

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================================================
# TRAINING
# =========================================================

best_val_loss = float("inf")
best_state = None
patience_counter = 0

history = []


for epoch in range(1, EPOCHS + 1):

    # ------------------------------
    # TRAIN
    # ------------------------------

    model.train()

    total_train_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(
            logits,
            y_batch
        )

        loss.backward()

        optimizer.step()

        total_train_loss += (
            loss.item()
            * len(X_batch)
        )

    train_loss = (
        total_train_loss
        /
        len(train_dataset)
    )


    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    total_val_loss = 0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            total_val_loss += (
                loss.item()
                * len(X_batch)
            )

    val_loss = (
        total_val_loss
        /
        len(val_dataset)
    )


    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss
    })


    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )


    # ------------------------------
    # EARLY STOPPING
    # ------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = {
            key: value.cpu().clone()
            for key, value
            in model.state_dict().items()
        }

        patience_counter = 0

    else:

        patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                "\nEarly stopping triggered."
            )

            break


# =========================================================
# RESTORE BEST MODEL
# =========================================================

model.load_state_dict(best_state)

model = model.to(device)


# =========================================================
# TEST
# =========================================================

model.eval()

all_probs = []
all_labels = []

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)

        logits = model(X_batch)

        probs = torch.sigmoid(logits)

        all_probs.extend(
            probs.cpu().numpy()
        )

        all_labels.extend(
            y_batch.numpy()
        )


all_probs = np.array(all_probs)

print("Probability min :", all_probs.min())
print("Probability max :", all_probs.max())
print("Probability mean:", all_probs.mean())

all_labels = np.array(
    all_labels
).astype(int)

predictions = (
    all_probs >= 0.5
).astype(int)


# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    all_labels,
    predictions
)

precision = precision_score(
    all_labels,
    predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    all_labels,
    all_probs
)

mcc = matthews_corrcoef(
    all_labels,
    predictions
)

cm = confusion_matrix(
    all_labels,
    predictions
)


print("\n================================")
print("TEST RESULTS")
print("================================")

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
    f"F1 Score : {f1:.4f}"
)

print(
    f"ROC-AUC  : {roc_auc:.4f}"
)

print(
    f"MCC      : {mcc:.4f}"
)

print("\nConfusion Matrix:")
print(cm)


# =========================================================
# SAVE MODEL
# =========================================================

model_dir = Path("models")
model_dir.mkdir(
    parents=True,
    exist_ok=True
)

model_path = (
    model_dir /
    "aapl_lstm_baseline.pt"
)

torch.save(
    model.state_dict(),
    model_path
)


# =========================================================
# SAVE HISTORY
# =========================================================

results_dir = Path("results")
results_dir.mkdir(
    parents=True,
    exist_ok=True
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    results_dir /
    "aapl_lstm_training_history.csv",
    index=False
)


# =========================================================
# SAVE PREDICTIONS
# =========================================================

pred_df = pd.DataFrame({

    "date": dates_test,

    "actual": all_labels,

    "prob_up": all_probs,

    "predicted": predictions
})

pred_df.to_csv(
    results_dir /
    "aapl_lstm_test_predictions.csv",
    index=False
)


# =========================================================
# SAVE METRICS
# =========================================================

metrics_df = pd.DataFrame([{

    "model":
        "LSTM_market_only",

    "stock":
        "AAPL",

    "seed":
        SEED,

    "lookback":
        X_train.shape[1],

    "accuracy":
        accuracy,

    "precision":
        precision,

    "recall":
        recall,

    "f1":
        f1,

    "roc_auc":
        roc_auc,

    "mcc":
        mcc
}])

metrics_df.to_csv(
    results_dir /
    "aapl_lstm_baseline_metrics.csv",
    index=False
)


print("\nSaved model:")
print(model_path)

print("\nSaved results in:")
print(results_dir)

print("\nTraining complete.")