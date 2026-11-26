from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModel
)


# =========================================================
# SETTINGS
# =========================================================

RAW_DIR = Path("data/raw")

MASTER_FILE = Path(
    "data/processed/"
    "all_stocks_with_split_clean_indexed.csv"
)

OUTPUT_FILE = Path(
    "data/processed/"
    "all_stocks_daily_news_embeddings.npz"
)

COUNT_FILE = Path(
    "data/processed/"
    "all_stocks_daily_headline_counts.csv"
)

CACHE_FILE = Path(
    "data/processed/"
    "unique_daily_headline_finbert_cache.npz"
)

MODEL_NAME = "ProsusAI/finbert"


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_headline(text):

    text = str(text)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# LOAD MASTER DATA
# =========================================================

master = pd.read_csv(
    MASTER_FILE
)

master["date"] = pd.to_datetime(
    master["date"]
)

master = master.sort_values(
    "row_id"
).reset_index(drop=True)


assert np.array_equal(
    master["row_id"].values,
    np.arange(len(master))
)


print("\n================================")
print("MASTER DATASET")
print("================================")

print("Rows:", len(master))

print(
    master["split"]
    .value_counts()
)


# =========================================================
# RECONSTRUCT ALL RAW HEADLINES
# =========================================================

records = []


for symbol in sorted(
    master["symbol"].unique()
):

    print("\nReading:", symbol)

    stock_dir = (
        RAW_DIR /
        symbol
    )


    # -----------------------------------------------------
    # FIND textPolarity
    # -----------------------------------------------------

    polarity_candidates = list(
        stock_dir.rglob(
            "textPolarity.csv"
        )
    )


    if not polarity_candidates:

        raise FileNotFoundError(
            f"{symbol}: "
            "textPolarity.csv missing"
        )


    polarity_path = (
        polarity_candidates[0]
    )

    actual_dir = (
        polarity_path.parent
    )


    polarity = pd.read_csv(
        polarity_path
    )


    # First unnamed column contains date
    if "Unnamed: 0" in polarity.columns:

        polarity = polarity.rename(
            columns={
                "Unnamed: 0":
                    "date"
            }
        )


    if "date" not in polarity.columns:

        raise RuntimeError(
            f"{symbol}: date column "
            "not detected."
        )


    polarity["date"] = (
        pd.to_datetime(
            polarity["date"],
            errors="coerce"
        )
    )


    # -----------------------------------------------------
    # ITERATION -> DATE
    # -----------------------------------------------------

    for i in range(
        len(polarity)
    ):

        date = polarity.iloc[i][
            "date"
        ]

        file_path = (
            actual_dir /
            f"headlinesIter{i}.csv"
        )


        if not file_path.exists():

            continue


        try:

            h = pd.read_csv(
                file_path
            )

        except Exception:

            continue


        if len(h) == 0:

            continue


        required = [
            "Titles",
            "Positive",
            "Neutral",
            "Negative"
        ]


        if not all(
            col in h.columns
            for col in required
        ):

            continue


        for _, row in h.iterrows():

            headline = str(
                row["Titles"]
            ).strip()


            if not headline:

                continue


            records.append({

                "symbol":
                    symbol,

                "date":
                    date,

                "headline":
                    headline,

                "headline_clean":
                    normalize_headline(
                        headline
                    ),

                "positive":
                    row["Positive"],

                "neutral":
                    row["Neutral"],

                "negative":
                    row["Negative"]
            })


all_headlines = pd.DataFrame(
    records
)


print("\n================================")
print("RAW HEADLINE CORPUS")
print("================================")

print(
    "Raw headline occurrences:",
    len(all_headlines)
)

print(
    "Unique normalized headlines:",
    all_headlines[
        "headline_clean"
    ].nunique()
)


# =========================================================
# NUMERIC SENTIMENT
# =========================================================

for col in [
    "positive",
    "neutral",
    "negative"
]:

    all_headlines[col] = (
        pd.to_numeric(
            all_headlines[col],
            errors="coerce"
        )
    )


all_headlines[
    [
        "positive",
        "neutral",
        "negative"
    ]
] = (
    all_headlines[
        [
            "positive",
            "neutral",
            "negative"
        ]
    ]
    .fillna(0.0)
)


# =========================================================
# RESTRICT TO CLEAN MULTIMODAL ROWS
# =========================================================

metadata = master[
    [
        "row_id",
        "symbol",
        "date",
        "split",
        "nextday_target"
    ]
].copy()


all_headlines = (
    all_headlines
    .merge(
        metadata,
        on=[
            "symbol",
            "date"
        ],
        how="inner"
    )
)


print(
    "\nHeadline occurrences "
    "after matching master rows:",
    len(all_headlines)
)


# =========================================================
# REMOVE DUPLICATES WITHIN SAME STOCK/DATE
# =========================================================

all_headlines = (

    all_headlines

    .sort_values(
        [
            "row_id",
            "headline_clean"
        ]
    )

    .drop_duplicates(
        subset=[
            "row_id",
            "headline_clean"
        ],
        keep="first"
    )

    .reset_index(drop=True)
)


print(
    "After stock/date deduplication:",
    len(all_headlines)
)


# =========================================================
# CROSS-SPLIT HEADLINE LEAKAGE CLEANING
# =========================================================
#
# Train gets priority.
# Validation removes anything seen in train.
# Test removes anything seen in train or validation.
#
# Same headline can remain multiple times INSIDE one split.
# =========================================================

clean_parts = []

blocked = set()

removed_counts = {}


for split_name in [
    "train",
    "validation",
    "test"
]:

    part = all_headlines[
        all_headlines["split"]
        == split_name
    ].copy()


    before = len(part)


    if split_name != "train":

        part = part[
            ~part[
                "headline_clean"
            ].isin(
                blocked
            )
        ].copy()


    after = len(part)

    removed_counts[
        split_name
    ] = before - after


    clean_parts.append(
        part
    )


    blocked.update(
        part[
            "headline_clean"
        ].unique()
    )


clean_headlines = pd.concat(
    clean_parts,
    ignore_index=True
)


print("\n================================")
print("CROSS-SPLIT CLEANING")
print("================================")

print(
    "Train removed:",
    removed_counts[
        "train"
    ]
)

print(
    "Validation removed:",
    removed_counts[
        "validation"
    ]
)

print(
    "Test removed:",
    removed_counts[
        "test"
    ]
)


# =========================================================
# VERIFY EVERY MASTER ROW STILL HAS NEWS
# =========================================================

available_ids = set(
    clean_headlines[
        "row_id"
    ]
)

required_ids = set(
    master[
        "row_id"
    ]
)


missing_ids = (
    required_ids
    -
    available_ids
)


print(
    "\nRows with no headline "
    "after cleaning:",
    len(missing_ids)
)


# =========================================================
# RECORD ROWS THAT LOST ALL HEADLINES
# =========================================================

missing_ids = sorted(
    list(missing_ids)
)

if missing_ids:

    print(
        "Example missing row IDs:",
        missing_ids[:20]
    )

    missing_df = master[
        master["row_id"].isin(
            missing_ids
        )
    ][
        [
            "row_id",
            "symbol",
            "date",
            "split",
            "nextday_target",
            "representative_headline"
        ]
    ].copy()

    missing_df.to_csv(
        "results/"
        "daily_news_missing_rows.csv",
        index=False
    )

    print(
        "\nMissing-row split distribution:"
    )

    print(
        missing_df[
            "split"
        ].value_counts()
    )

    print(
        "\nThese rows will be excluded "
        "from all-news experiments."
    )

# =========================================================
# FINAL CROSS-SPLIT VERIFICATION
# =========================================================

train_headlines = set(

    clean_headlines[
        clean_headlines["split"]
        == "train"
    ][
        "headline_clean"
    ]
)

val_headlines = set(

    clean_headlines[
        clean_headlines["split"]
        == "validation"
    ][
        "headline_clean"
    ]
)

test_headlines = set(

    clean_headlines[
        clean_headlines["split"]
        == "test"
    ][
        "headline_clean"
    ]
)


print("\n================================")
print("FINAL HEADLINE OVERLAP")
print("================================")

print(
    "Train ↔ Validation:",
    len(
        train_headlines
        &
        val_headlines
    )
)

print(
    "Train ↔ Test:",
    len(
        train_headlines
        &
        test_headlines
    )
)

print(
    "Validation ↔ Test:",
    len(
        val_headlines
        &
        test_headlines
    )
)


# =========================================================
# UNIQUE HEADLINES TO ENCODE
# =========================================================

unique_texts = (

    clean_headlines[
        [
            "headline_clean",
            "headline"
        ]
    ]

    .drop_duplicates(
        subset=[
            "headline_clean"
        ]
    )

    .reset_index(drop=True)
)


print("\n================================")
print("FINBERT ENCODING")
print("================================")

print(
    "Unique headlines to encode:",
    len(unique_texts)
)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)


BATCH_SIZE = (
    64
    if torch.cuda.is_available()
    else 16
)


print(
    "Device:",
    device
)

print(
    "Batch size:",
    BATCH_SIZE
)


# =========================================================
# FINBERT
# =========================================================

tokenizer = (
    AutoTokenizer
    .from_pretrained(
        MODEL_NAME
    )
)

model = (
    AutoModel
    .from_pretrained(
        MODEL_NAME
    )
)

model.to(
    device
)

model.eval()


# =========================================================
# ENCODE UNIQUE HEADLINES
# =========================================================

texts = (
    unique_texts[
        "headline"
    ]
    .astype(str)
    .tolist()
)


embedding_batches = []


for start in range(
    0,
    len(texts),
    BATCH_SIZE
):

    end = min(
        start + BATCH_SIZE,
        len(texts)
    )


    batch = texts[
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

        key:
            value.to(device)

        for key, value
        in inputs.items()
    }


    with torch.no_grad():

        outputs = model(
            **inputs
        )


    cls_embeddings = (

        outputs
        .last_hidden_state[
            :, 0, :
        ]

        .cpu()
        .numpy()
    )


    embedding_batches.append(
        cls_embeddings
    )


    print(
        f"{end}/{len(texts)}",
        end="\r"
    )


headline_embeddings = np.vstack(
    embedding_batches
).astype(
    np.float32
)


print(
    "\nHeadline embedding matrix:",
    headline_embeddings.shape
)


# =========================================================
# EMBEDDING LOOKUP
# =========================================================

embedding_lookup = {

    headline:
        i

    for i, headline
    in enumerate(
        unique_texts[
            "headline_clean"
        ]
    )
}


clean_headlines[
    "embedding_index"
] = (

    clean_headlines[
        "headline_clean"
    ]
    .map(
        embedding_lookup
    )
)


# =========================================================
# DAILY AGGREGATION
# =========================================================

num_rows = len(master)

embedding_dim = (
    headline_embeddings.shape[1]
)


X_mean = np.zeros(
    (
        num_rows,
        embedding_dim
    ),
    dtype=np.float32
)


X_weighted = np.zeros(
    (
        num_rows,
        embedding_dim
    ),
    dtype=np.float32
)


headline_counts = np.zeros(
    num_rows,
    dtype=np.int64
)


for row_id, group in (
    clean_headlines.groupby(
        "row_id"
    )
):

    row_id = int(
        row_id
    )


    indices = (
        group[
            "embedding_index"
        ]
        .values
        .astype(int)
    )


    vectors = (
        headline_embeddings[
            indices
        ]
    )


    # -----------------------------------------
    # SIMPLE MEAN
    # -----------------------------------------

    X_mean[
        row_id
    ] = (
        vectors.mean(
            axis=0
        )
    )


    # -----------------------------------------
    # SENTIMENT-CONFIDENCE WEIGHTED MEAN
    #
    # Less weight for highly neutral headlines.
    # -----------------------------------------

    weights = (

        1.0
        -
        group[
            "neutral"
        ].values.astype(
            np.float32
        )
    )


    weights = np.clip(
        weights,
        0.05,
        1.0
    )


    X_weighted[
        row_id
    ] = np.average(
        vectors,
        axis=0,
        weights=weights
    )


    headline_counts[
        row_id
    ] = len(group)


# =========================================================
# METADATA
# =========================================================

y = (
    master[
        "nextday_target"
    ]
    .values
    .astype(
        np.int64
    )
)


dates = np.array(
    master["date"],
    dtype="datetime64[ns]"
)


symbols = np.array(
    master[
        "symbol"
    ].astype(str),
    dtype="<U8"
)


splits = np.array(
    master[
        "split"
    ].astype(str),
    dtype="<U12"
)


row_ids = (
    master[
        "row_id"
    ]
    .values
    .astype(
        np.int64
    )
)


# =========================================================
# SANITY CHECK
# =========================================================

# =========================================================
# VALID ROW MASK
# =========================================================

valid_mask = (
    headline_counts > 0
)

print(
    "\nUsable daily-news rows:",
    valid_mask.sum()
)

print(
    "Excluded daily-news rows:",
    (~valid_mask).sum()
)


# All valid rows must contain finite embeddings
assert not np.isnan(
    X_mean[
        valid_mask
    ]
).any()

assert not np.isnan(
    X_weighted[
        valid_mask
    ]
).any()


# Mark invalid rows explicitly.
# This prevents us from accidentally training
# a model on artificial zero vectors later.
X_mean[
    ~valid_mask
] = np.nan

X_weighted[
    ~valid_mask
] = np.nan


print("\n================================")
print("DAILY NEWS REPRESENTATIONS")
print("================================")

print(
    "Mean embedding:",
    X_mean.shape
)

print(
    "Weighted embedding:",
    X_weighted.shape
)

print(
    "Minimum headlines/day:",
    headline_counts.min()
)

print(
    "Maximum headlines/day:",
    headline_counts.max()
)

print(
    "Mean headlines/day:",
    headline_counts.mean()
)


# =========================================================
# SAVE FINAL DAILY REPRESENTATIONS
# =========================================================

np.savez_compressed(

    OUTPUT_FILE,

    X_mean=X_mean,

    X_weighted=X_weighted,

    headline_counts=
        headline_counts,

    valid_mask=
        valid_mask,

    y=y,

    dates=dates,

    symbols=symbols,

    splits=splits,

    row_ids=row_ids
)


# =========================================================
# SAVE CACHE
# =========================================================

np.savez_compressed(

    CACHE_FILE,

    embeddings=
        headline_embeddings,

    headlines=np.array(
        unique_texts[
            "headline_clean"
        ].values,
        dtype=str
    )
)


# =========================================================
# SAVE COUNTS
# =========================================================

count_df = master[
    [
        "row_id",
        "symbol",
        "date",
        "split",
        "nextday_target"
    ]
].copy()


count_df[
    "headline_count"
] = headline_counts


count_df.to_csv(
    COUNT_FILE,
    index=False
)

count_df[
    "usable_all_news"
] = valid_mask

print("\nSaved:")
print(OUTPUT_FILE)
print(CACHE_FILE)
print(COUNT_FILE)

print("\nStep 18 complete.")