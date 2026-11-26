from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel


MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 32

INPUT_FILE = Path(
    "data/processed/all_stocks_with_split_clean.csv"
)

OUTPUT_FILE = Path(
    "data/processed/all_stocks_finbert_embeddings_clean.npz"
)


# =========================================================
# LOAD CLEAN DATASET
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "symbol"]
).reset_index(drop=True)

# Permanent row identifier
df["row_id"] = np.arange(len(df))


print("\n================================")
print("CLEAN MULTIMODAL DATASET")
print("================================")

print("Rows:", len(df))
print("Stocks:", df["symbol"].nunique())

print("\nSplit counts:")
print(df["split"].value_counts())

print("\nTarget distribution:")
print(
    df["nextday_target"]
    .value_counts()
    .sort_index()
)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nDevice:", device)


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
# HEADLINES
# =========================================================

headlines = (
    df["representative_headline"]
    .astype(str)
    .tolist()
)

embeddings = []


# =========================================================
# BATCH EXTRACTION
# =========================================================

for start in range(
    0,
    len(headlines),
    BATCH_SIZE
):

    end = min(
        start + BATCH_SIZE,
        len(headlines)
    )

    batch = headlines[start:end]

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

        outputs = model(**inputs)

    cls_embeddings = (
        outputs
        .last_hidden_state[:, 0, :]
        .cpu()
        .numpy()
    )

    embeddings.append(
        cls_embeddings
    )

    print(
        f"{end}/{len(headlines)}",
        end="\r"
    )


# =========================================================
# ARRAYS
# =========================================================

X_text = np.vstack(
    embeddings
).astype(np.float32)

y = (
    df["nextday_target"]
    .values
    .astype(np.int64)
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

row_ids = df[
    "row_id"
].values.astype(np.int64)


# =========================================================
# CHECKS
# =========================================================

print("\n\n================================")
print("FINAL EMBEDDINGS")
print("================================")

print(
    "Text embedding shape:",
    X_text.shape
)

print(
    "Target shape:",
    y.shape
)

print(
    "Expected rows:",
    len(df)
)

assert X_text.shape[0] == len(df)

assert X_text.shape[1] == 768


# =========================================================
# SAVE
# =========================================================

np.savez_compressed(
    OUTPUT_FILE,

    X_text=X_text,
    y=y,

    dates=dates,
    symbols=symbols,
    splits=splits,
    row_ids=row_ids
)


# Save row IDs into CSV too
df.to_csv(
    "data/processed/all_stocks_with_split_clean_indexed.csv",
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print(
    "data/processed/"
    "all_stocks_with_split_clean_indexed.csv"
)

print("\nCompleted successfully.")