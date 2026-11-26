from pathlib import Path
import pandas as pd
import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModel
)

# ============================================
# SETTINGS
# ============================================

MODEL_NAME = "ProsusAI/finbert"

INPUT_FILE = Path(
    "data/processed/aapl_nextday_research.csv"
)

OUTPUT_FILE = Path(
    "data/processed/aapl_finbert_embeddings.npz"
)

# ============================================
# LOAD DATA
# ============================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)

df = df.sort_values(
    "date"
).reset_index(drop=True)

print("\nShape:", df.shape)

print("\nDate range:")
print(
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

# ============================================
# DEVICE
# ============================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nDevice:", device)

# ============================================
# LOAD FINBERT
# ============================================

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

# ============================================
# EXTRACT EMBEDDINGS
# ============================================

embeddings = []

headlines = df[
    "representative_headline"
].astype(str).tolist()

for i, headline in enumerate(headlines):

    inputs = tokenizer(
        headline,
        return_tensors="pt",
        truncation=True,
        padding=True,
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

    # CLS representation
    cls_embedding = (
        outputs
        .last_hidden_state[:, 0, :]
        .squeeze(0)
        .cpu()
        .numpy()
    )

    embeddings.append(
        cls_embedding
    )

    print(
        f"{i+1}/{len(headlines)}",
        end="\r"
    )

# ============================================
# CONVERT TO NUMPY
# ============================================

X = np.array(
    embeddings,
    dtype=np.float32
)

y = df[
    "nextday_target"
].values.astype(
    np.int64
)

dates = np.array(
    pd.to_datetime(df["date"]),
    dtype="datetime64[ns]"
)

print("\n\nEmbedding shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)

# ============================================
# SAVE
# ============================================

np.savez(
    OUTPUT_FILE,
    X=X,
    y=y,
    dates=dates
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nExample embedding:")
print(X[0][:10])

print("\nDone.")