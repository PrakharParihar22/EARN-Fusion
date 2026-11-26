from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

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


sys.path.append(
    str(Path.cwd())
)

from src.models.deep_fusion import (
    DeepFusionModel
)


# =========================================================
# SETTINGS
# =========================================================

SEED = 42

BATCH_SIZE = 64

EPOCHS = 60

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 1e-4

PATIENCE = 10


TEXT_FILE = Path(
    "data/processed/"
    "all_stocks_finbert_embeddings_clean.npz"
)

MARKET_FILE = Path(
    "data/processed/"
    "all_stocks_market_sequences_clean.npz"
)

RESULTS_DIR = Path(
    "results"
)

MODEL_DIR = Path(
    "models"
)


RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)


if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        SEED
    )


# =========================================================
# DEVICE
# =========================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)


print("\nUsing device:")
print(device)


# =========================================================
# LOAD TEXT DATA
# =========================================================

text_data = np.load(
    TEXT_FILE
)

X_text = text_data[
    "X_text"
]

text_y = text_data[
    "y"
]

text_dates = text_data[
    "dates"
]

text_symbols = text_data[
    "symbols"
]

text_splits = text_data[
    "splits"
]

text_row_ids = text_data[
    "row_ids"
]


# =========================================================
# LOAD MARKET DATA
# =========================================================

market_data = np.load(
    MARKET_FILE
)

X_market = market_data[
    "X_market"
]

market_y = market_data[
    "y"
]

market_dates = market_data[
    "dates"
]

market_symbols = market_data[
    "symbols"
]

market_splits = market_data[
    "splits"
]

market_row_ids = market_data[
    "row_ids"
]


# =========================================================
# VERIFY ALIGNMENT
# =========================================================

assert np.array_equal(
    text_row_ids,
    market_row_ids
)

assert np.array_equal(
    text_y,
    market_y
)

assert np.array_equal(
    text_symbols,
    market_symbols
)

assert np.array_equal(
    text_splits,
    market_splits
)


print("\n================================")
print("ALIGNMENT")
print("================================")

print(
    "Text:",
    X_text.shape
)

print(
    "Market:",
    X_market.shape
)

print(
    "Targets:",
    text_y.shape
)

print(
    "\nText ↔ Market alignment verified."
)


# =========================================================
# SPLIT MASKS
# =========================================================

train_mask = (
    text_splits == "train"
)

val_mask = (
    text_splits == "validation"
)

test_mask = (
    text_splits == "test"
)


X_market_train = (
    X_market[train_mask]
)

X_text_train = (
    X_text[train_mask]
)

y_train = (
    text_y[train_mask]
)


X_market_val = (
    X_market[val_mask]
)

X_text_val = (
    X_text[val_mask]
)

y_val = (
    text_y[val_mask]
)


X_market_test = (
    X_market[test_mask]
)

X_text_test = (
    X_text[test_mask]
)

y_test = (
    text_y[test_mask]
)


dates_test = (
    text_dates[test_mask]
)

symbols_test = (
    text_symbols[test_mask]
)


print("\n================================")
print("DATA SPLITS")
print("================================")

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


# =========================================================
# TORCH DATASET
# =========================================================

def make_dataset(
    market,
    text,
    labels
):

    return TensorDataset(

        torch.tensor(
            market,
            dtype=torch.float32
        ),

        torch.tensor(
            text,
            dtype=torch.float32
        ),

        torch.tensor(
            labels,
            dtype=torch.float32
        )
    )


train_dataset = make_dataset(
    X_market_train,
    X_text_train,
    y_train
)

val_dataset = make_dataset(
    X_market_val,
    X_text_val,
    y_val
)

test_dataset = make_dataset(
    X_market_test,
    X_text_test,
    y_test
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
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

model = DeepFusionModel(

    market_input_size=16,

    market_hidden_size=64,

    text_input_size=768,

    dropout=0.30
)

model = model.to(
    device
)


# =========================================================
# LOSS
# =========================================================

negative = np.sum(
    y_train == 0
)

positive = np.sum(
    y_train == 1
)


pos_weight = torch.tensor(

    [
        negative
        /
        positive
    ],

    dtype=torch.float32,

    device=device
)


print(
    "\nPositive class weight:",
    pos_weight.item()
)


criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# =========================================================
# OPTIMIZER
# =========================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


# =========================================================
# TRAINING
# =========================================================

best_val_auc = -np.inf

best_state = None

patience_counter = 0

history = []


for epoch in range(
    1,
    EPOCHS + 1
):


    # -----------------------------------------------------
    # TRAIN
    # -----------------------------------------------------

    model.train()

    total_train_loss = 0


    for (
        market_batch,
        text_batch,
        y_batch
    ) in train_loader:


        market_batch = (
            market_batch.to(device)
        )

        text_batch = (
            text_batch.to(device)
        )

        y_batch = (
            y_batch.to(device)
        )


        optimizer.zero_grad()


        logits = model(
            market_batch,
            text_batch
        )


        loss = criterion(
            logits,
            y_batch
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )


        optimizer.step()


        total_train_loss += (
            loss.item()
            *
            len(y_batch)
        )


    train_loss = (

        total_train_loss
        /
        len(train_dataset)
    )


    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    model.eval()


    val_losses = []

    val_probs = []

    val_labels = []


    with torch.no_grad():


        for (
            market_batch,
            text_batch,
            y_batch
        ) in val_loader:


            market_batch = (
                market_batch.to(device)
            )

            text_batch = (
                text_batch.to(device)
            )

            y_batch = (
                y_batch.to(device)
            )


            logits = model(
                market_batch,
                text_batch
            )


            loss = criterion(
                logits,
                y_batch
            )


            val_losses.append(
                loss.item()
                *
                len(y_batch)
            )


            probabilities = (
                torch.sigmoid(
                    logits
                )
            )


            val_probs.extend(
                probabilities
                .cpu()
                .numpy()
            )


            val_labels.extend(
                y_batch
                .cpu()
                .numpy()
            )


    val_loss = (

        sum(val_losses)
        /
        len(val_dataset)
    )


    val_probs = np.array(
        val_probs
    )

    val_labels = np.array(
        val_labels
    ).astype(int)


    val_auc = roc_auc_score(
        val_labels,
        val_probs
    )


    history.append({

        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "val_loss":
            val_loss,

        "val_auc":
            val_auc
    })


    print(

        f"Epoch {epoch:02d} | "

        f"Train Loss: "
        f"{train_loss:.4f} | "

        f"Val Loss: "
        f"{val_loss:.4f} | "

        f"Val AUC: "
        f"{val_auc:.4f}"
    )


    # -----------------------------------------------------
    # EARLY STOPPING ON VALIDATION AUC
    # -----------------------------------------------------

    if val_auc > best_val_auc:


        best_val_auc = (
            val_auc
        )


        best_state = {

            key:
                value
                .detach()
                .cpu()
                .clone()

            for key, value
            in model.state_dict().items()
        }


        patience_counter = 0


    else:


        patience_counter += 1


        if (
            patience_counter
            >= PATIENCE
        ):


            print(
                "\nEarly stopping triggered."
            )

            break


# =========================================================
# RESTORE BEST MODEL
# =========================================================

model.load_state_dict(
    best_state
)

model = model.to(
    device
)


print(
    "\nBest validation AUC:",
    round(
        best_val_auc,
        4
    )
)


# =========================================================
# TEST
# =========================================================

model.eval()


test_probs = []

test_actual = []


with torch.no_grad():


    for (
        market_batch,
        text_batch,
        y_batch
    ) in test_loader:


        market_batch = (
            market_batch.to(device)
        )

        text_batch = (
            text_batch.to(device)
        )


        logits = model(
            market_batch,
            text_batch
        )


        probabilities = (
            torch.sigmoid(
                logits
            )
        )


        test_probs.extend(
            probabilities
            .cpu()
            .numpy()
        )


        test_actual.extend(
            y_batch.numpy()
        )


test_probs = np.array(
    test_probs
)

test_actual = np.array(
    test_actual
).astype(int)


predictions = (
    test_probs >= 0.5
).astype(int)


# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    test_actual,
    predictions
)

balanced_accuracy = (
    balanced_accuracy_score(
        test_actual,
        predictions
    )
)

precision = precision_score(
    test_actual,
    predictions,
    zero_division=0
)

recall = recall_score(
    test_actual,
    predictions,
    zero_division=0
)

f1 = f1_score(
    test_actual,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    test_actual,
    test_probs
)

mcc = matthews_corrcoef(
    test_actual,
    predictions
)

cm = confusion_matrix(
    test_actual,
    predictions
)


print("\n================================")
print("DEEP FUSION TEST RESULTS")
print("================================")

print(
    f"Accuracy          : "
    f"{accuracy:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{balanced_accuracy:.4f}"
)

print(
    f"Precision         : "
    f"{precision:.4f}"
)

print(
    f"Recall            : "
    f"{recall:.4f}"
)

print(
    f"F1                : "
    f"{f1:.4f}"
)

print(
    f"ROC-AUC           : "
    f"{roc_auc:.4f}"
)

print(
    f"MCC               : "
    f"{mcc:.4f}"
)

print(
    "\nConfusion Matrix:"
)

print(cm)


# =========================================================
# SAVE MODEL
# =========================================================

MODEL_PATH = (

    MODEL_DIR
    /
    "deep_fusion_baseline.pt"
)


torch.save(

    model.state_dict(),

    MODEL_PATH
)


# =========================================================
# SAVE TRAINING HISTORY
# =========================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(

    RESULTS_DIR
    /
    "deep_fusion_training_history.csv",

    index=False
)


# =========================================================
# SAVE TEST PREDICTIONS
# =========================================================

pred_df = pd.DataFrame({

    "symbol":
        symbols_test,

    "date":
        dates_test,

    "actual":
        test_actual,

    "prob_up":
        test_probs,

    "predicted":
        predictions
})


pred_df.to_csv(

    RESULTS_DIR
    /
    "deep_fusion_test_predictions.csv",

    index=False
)


# =========================================================
# SAVE OVERALL METRICS
# =========================================================

overall_metrics = pd.DataFrame([{

    "model":
        "FinBERT_LSTM_DeepFusion",

    "seed":
        SEED,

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
        roc_auc,

    "mcc":
        mcc,

    "best_validation_auc":
        best_val_auc
}])


overall_metrics.to_csv(

    RESULTS_DIR
    /
    "deep_fusion_overall_metrics.csv",

    index=False
)


# =========================================================
# PER-STOCK RESULTS
# =========================================================

stock_results = []


for symbol in sorted(
    np.unique(
        symbols_test
    )
):


    mask = (
        symbols_test
        == symbol
    )


    actual = (
        test_actual[
            mask
        ]
    )

    probs = (
        test_probs[
            mask
        ]
    )

    preds = (
        predictions[
            mask
        ]
    )


    if len(
        np.unique(
            actual
        )
    ) > 1:

        stock_auc = (
            roc_auc_score(
                actual,
                probs
            )
        )

    else:

        stock_auc = np.nan


    stock_results.append({

        "symbol":
            symbol,

        "samples":
            len(actual),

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

        "f1":
            f1_score(
                actual,
                preds,
                zero_division=0
            ),

        "roc_auc":
            stock_auc,

        "mcc":
            matthews_corrcoef(
                actual,
                preds
            )
    })


stock_df = pd.DataFrame(
    stock_results
)


stock_df.to_csv(

    RESULTS_DIR
    /
    "deep_fusion_per_stock_metrics.csv",

    index=False
)


print("\n================================")
print("PER-STOCK RESULTS")
print("================================")

print(
    stock_df.to_string(
        index=False
    )
)


print("\nSaved model:")
print(MODEL_PATH)

print("\nTraining complete.")