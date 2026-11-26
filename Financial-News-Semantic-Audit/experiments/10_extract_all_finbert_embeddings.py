from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel


MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 32

INPUT_FILE = Path(
    "data/processed/all_stocks_multimodal.csv"
)

OUTPUT_FILE = Path(
    "data/processed/all_stocks_finbert_embeddings.npz"
)

SPLIT_FILE = Path(
    "data/processed/all_stocks_with_split.csv"
)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)

df = df.sort_values(
    ["date", "symbol"]
).reset_index(drop=True)

print("\n================================")
print("DATASET")
print("================================")

print("Rows:", len(df))
print("Stocks:", df["symbol"].nunique())

print(
    "Date range:",
    df["date"].min(),
    "to",
    df["date"].max()
)

print("\nTarget distribution:")
print(
    df["nextday_target"]
    .value_counts()
    .sort_index()
)


# =========================================================
# QUICK DUPLICATE CHECK
# =========================================================

print("\n================================")
print("HEADLINE SANITY CHECK")
print("================================")

print(
    "Unique headlines:",
    df["representative_headline"].nunique()
)

print(
    "Duplicate symbol/date rows:",
    df.duplicated(
        subset=["symbol", "date"]
    ).sum()
)

print(
    "Duplicate exact headlines:",
    df["representative_headline"]
    .duplicated()
    .sum()
)


# =========================================================
# GLOBAL CHRONOLOGICAL SPLIT
# =========================================================
#
# IMPORTANT:
# Split using UNIQUE CALENDAR DATES,
# not individual rows.
#
# This prevents:
#
# AAPL 2022-06-01 -> train
# TSLA 2022-06-01 -> test
#
# which would create temporal leakage.
#

unique_dates = np.array(
    sorted(
        df["date"].unique()
    ),
    dtype="datetime64[ns]"
)

num_dates = len(unique_dates)

train_date_end = int(
    num_dates * 0.70
)

val_date_end = int(
    num_dates * 0.85
)

train_dates = unique_dates[
    :train_date_end
]

val_dates = unique_dates[
    train_date_end:val_date_end
]

test_dates = unique_dates[
    val_date_end:
]


train_last_date = train_dates[-1]
val_last_date = val_dates[-1]


def assign_split(date):

    date = np.datetime64(date)

    if date <= train_last_date:
        return "train"

    elif date <= val_last_date:
        return "validation"

    return "test"


df["split"] = df["date"].apply(
    assign_split
)


print("\n================================")
print("GLOBAL CHRONOLOGICAL SPLIT")
print("================================")

print(
    "Unique dates:",
    num_dates
)

print(
    "Train date range:",
    pd.Timestamp(train_dates[0]),
    "to",
    pd.Timestamp(train_dates[-1])
)

print(
    "Validation date range:",
    pd.Timestamp(val_dates[0]),
    "to",
    pd.Timestamp(val_dates[-1])
)

print(
    "Test date range:",
    pd.Timestamp(test_dates[0]),
    "to",
    pd.Timestamp(test_dates[-1])
)


for split in [
    "train",
    "validation",
    "test"
]:

    subset = df[
        df["split"] == split
    ]

    print(
        f"\n{split.upper()}:",
        len(subset)
    )

    print(
        subset[
            "nextday_target"
        ]
        .value_counts()
        .sort_index()
    )


# =========================================================
# SAVE SPLIT DATASET
# =========================================================

df.to_csv(
    SPLIT_FILE,
    index=False
)

print("\nSaved split dataset:")
print(SPLIT_FILE)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nDevice:")
print(device)


# =========================================================
# LOAD FINBERT
# =========================================================

print("\nLoading FinBERT...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModel.from_pretrained(
    MODEL_NAME
)

model.to(device)
model.eval()

print("FinBERT loaded.")


# =========================================================
# BATCH EMBEDDING EXTRACTION
# =========================================================

headlines = (
    df["representative_headline"]
    .astype(str)
    .tolist()
)

all_embeddings = []


for start in range(
    0,
    len(headlines),
    BATCH_SIZE
):

    end = min(
        start + BATCH_SIZE,
        len(headlines)
    )

    batch = headlines[
        start:end
    ]

    inputs = tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value
        in inputs.items()
    }

    with torch.no_grad():

        outputs = model(
            **inputs
        )

    # CLS token representation
    cls_embeddings = (
        outputs
        .last_hidden_state[:, 0, :]
        .cpu()
        .numpy()
    )

    all_embeddings.append(
        cls_embeddings
    )

    print(
        f"{end}/{len(headlines)}",
        end="\r"
    )


X = np.vstack(
    all_embeddings
).astype(
    np.float32
)


# =========================================================
# LABELS / METADATA
# =========================================================

y = df[
    "nextday_target"
].values.astype(
    np.int64
)

dates = np.array(
    df["date"],
    dtype="datetime64[ns]"
)

symbols = np.array(
    df["symbol"].astype(str),
    dtype="<U8"
)

splits = np.array(
    df["split"].astype(str),
    dtype="<U12"
)


# =========================================================
# FINAL CHECK
# =========================================================

print("\n\n================================")
print("FINBERT EMBEDDINGS")
print("================================")

print(
    "Embedding shape:",
    X.shape
)

print(
    "Target shape:",
    y.shape
)

print(
    "Dates shape:",
    dates.shape
)

print(
    "Symbols shape:",
    symbols.shape
)

assert len(X) == len(df)
assert len(y) == len(df)


# =========================================================
# SAVE
# =========================================================

np.savez_compressed(
    OUTPUT_FILE,

    X=X,
    y=y,

    dates=dates,
    symbols=symbols,
    splits=splits
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nCompleted successfully.")