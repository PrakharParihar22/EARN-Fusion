from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler


# =========================================================
# SETTINGS
# =========================================================

RAW_DIR = Path("data/raw")

INPUT_CSV = Path(
    "data/processed/all_stocks_with_split_clean_indexed.csv"
)

TEXT_FILE = Path(
    "data/processed/all_stocks_finbert_embeddings_clean.npz"
)

OUTPUT_FILE = Path(
    "data/processed/all_stocks_market_sequences_clean.npz"
)

SCALER_DIR = Path(
    "models/market_scalers"
)

SCALER_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOOKBACK = 20


FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "adjclose",
    "volume",
    "rsi",
    "12-Day EMA",
    "26-Day EMA",
    "MACD",
    "SAR",
    "Upper Band",
    "Middle Band",
    "Lower Band",
    "Slow k",
    "Slow d"
]


# =========================================================
# LOAD MASTER DATASET
# =========================================================

df = pd.read_csv(INPUT_CSV)

df["date"] = pd.to_datetime(
    df["date"]
)

df = df.sort_values(
    ["date", "symbol"]
).reset_index(drop=True)


print("\n================================")
print("MASTER DATASET")
print("================================")

print("Rows:", len(df))

print("\nSplit counts:")
print(
    df["split"].value_counts()
)


# =========================================================
# LOAD TEXT FILE FOR ALIGNMENT CHECK
# =========================================================

text_data = np.load(
    TEXT_FILE
)

text_row_ids = text_data[
    "row_ids"
]

text_y = text_data[
    "y"
]

text_symbols = text_data[
    "symbols"
]

text_splits = text_data[
    "splits"
]


assert len(df) == len(text_row_ids)

assert np.array_equal(
    df["row_id"].values,
    text_row_ids
)

assert np.array_equal(
    df["nextday_target"].values,
    text_y
)


print("\nText alignment verified.")


# =========================================================
# GLOBAL TRAIN CUT-OFF
# =========================================================

train_rows = df[
    df["split"] == "train"
]

train_last_date = (
    train_rows["date"].max()
)


print("\nTrain last date:")
print(train_last_date)


# =========================================================
# STORAGE
# =========================================================

X_market = []

targets = []
dates = []
symbols = []
splits = []
row_ids = []

failed_rows = []


# =========================================================
# PROCESS EACH STOCK
# =========================================================

for symbol in sorted(
    df["symbol"].unique()
):

    print("\n================================")
    print(symbol)
    print("================================")

    symbol_rows = df[
        df["symbol"] == symbol
    ].copy()

    stock_folder = (
        RAW_DIR /
        symbol
    )


    # -----------------------------------------------------
    # FIND RAW MARKET FILE
    # -----------------------------------------------------

    stock_files = list(
        stock_folder.rglob(
            "stocks_ts_*.csv"
        )
    )

    if not stock_files:

        raise FileNotFoundError(
            f"{symbol}: stock file missing"
        )

    market_path = stock_files[0]

    print(
        "Using:",
        market_path
    )


    # -----------------------------------------------------
    # LOAD MARKET DATA
    # -----------------------------------------------------

    market = pd.read_csv(
        market_path
    )

    market["date"] = pd.to_datetime(
        market["date"],
        errors="coerce"
    )

    market = market.sort_values(
        "date"
    ).reset_index(drop=True)


    # -----------------------------------------------------
    # KEEP SAFE FEATURES ONLY
    # -----------------------------------------------------

    market_clean = market[
        ["date"] + FEATURES
    ].copy()

    market_clean = (
        market_clean
        .dropna()
        .reset_index(drop=True)
    )


    print(
        "Clean market rows:",
        len(market_clean)
    )


    # -----------------------------------------------------
    # FIT SCALER ONLY ON TRAINING HISTORY
    # -----------------------------------------------------

    scaler_train = market_clean[
        market_clean["date"]
        <= train_last_date
    ]


    if len(scaler_train) == 0:

        raise RuntimeError(
            f"{symbol}: no training market data"
        )


    scaler = StandardScaler()

    scaler.fit(
        scaler_train[FEATURES]
    )


    # Save scaler
    joblib.dump(
        scaler,
        SCALER_DIR /
        f"{symbol.lower()}_scaler.pkl"
    )


    # -----------------------------------------------------
    # TRANSFORM ENTIRE MARKET HISTORY
    # -----------------------------------------------------

    scaled_values = scaler.transform(
        market_clean[FEATURES]
    )


    scaled_market = pd.DataFrame(
        scaled_values,
        columns=FEATURES
    )

    scaled_market[
        "date"
    ] = market_clean[
        "date"
    ].values


    # -----------------------------------------------------
    # DATE -> ROW INDEX
    # -----------------------------------------------------

    date_to_index = {

        date: idx

        for idx, date
        in enumerate(
            scaled_market["date"]
        )
    }


    successful = 0


    # -----------------------------------------------------
    # CREATE SEQUENCE FOR EACH MULTIMODAL ROW
    # -----------------------------------------------------

    for _, row in symbol_rows.iterrows():

        target_date = row["date"]

        if target_date not in date_to_index:

            failed_rows.append({
                "row_id":
                    row["row_id"],

                "symbol":
                    symbol,

                "date":
                    target_date,

                "reason":
                    "date_not_found"
            })

            continue


        end_idx = (
            date_to_index[
                target_date
            ]
        )


        start_idx = (
            end_idx
            - LOOKBACK
            + 1
        )


        if start_idx < 0:

            failed_rows.append({
                "row_id":
                    row["row_id"],

                "symbol":
                    symbol,

                "date":
                    target_date,

                "reason":
                    "insufficient_history"
            })

            continue


        sequence = (
            scaled_market
            .iloc[
                start_idx:
                end_idx + 1
            ][FEATURES]
            .values
        )


        if sequence.shape != (
            LOOKBACK,
            len(FEATURES)
        ):

            failed_rows.append({
                "row_id":
                    row["row_id"],

                "symbol":
                    symbol,

                "date":
                    target_date,

                "reason":
                    "wrong_sequence_shape"
            })

            continue


        X_market.append(
            sequence.astype(
                np.float32
            )
        )

        targets.append(
            int(
                row[
                    "nextday_target"
                ]
            )
        )

        dates.append(
            target_date
        )

        symbols.append(
            symbol
        )

        splits.append(
            row["split"]
        )

        row_ids.append(
            int(
                row["row_id"]
            )
        )

        successful += 1


    print(
        "Sequences created:",
        successful,
        "/",
        len(symbol_rows)
    )


# =========================================================
# CONVERT ARRAYS
# =========================================================

X_market = np.array(
    X_market,
    dtype=np.float32
)

y = np.array(
    targets,
    dtype=np.int64
)

dates = np.array(
    pd.to_datetime(dates),
    dtype="datetime64[ns]"
)

symbols = np.array(
    symbols,
    dtype="<U8"
)

splits = np.array(
    splits,
    dtype="<U12"
)

row_ids = np.array(
    row_ids,
    dtype=np.int64
)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n\n================================")
print("FINAL MARKET DATASET")
print("================================")

print(
    "Market sequence shape:",
    X_market.shape
)

print(
    "Target shape:",
    y.shape
)

print(
    "Row IDs:",
    row_ids.shape
)

print(
    "Failed rows:",
    len(failed_rows)
)


# =========================================================
# ALIGNMENT CHECK
# =========================================================

if len(failed_rows) == 0:

    assert len(row_ids) == len(df)

    # Because processing happened stock-by-stock,
    # reorder arrays back to master row_id order.

    order = np.argsort(
        row_ids
    )

    X_market = X_market[
        order
    ]

    y = y[
        order
    ]

    dates = dates[
        order
    ]

    symbols = symbols[
        order
    ]

    splits = splits[
        order
    ]

    row_ids = row_ids[
        order
    ]


    assert np.array_equal(
        row_ids,
        text_row_ids
    )

    assert np.array_equal(
        y,
        text_y
    )

    assert np.array_equal(
        symbols,
        text_symbols
    )

    assert np.array_equal(
        splits,
        text_splits
    )


    print(
        "\nMarket ↔ Text alignment verified."
    )


# =========================================================
# SPLIT COUNTS
# =========================================================

print("\n================================")
print("SPLIT COUNTS")
print("================================")

for split_name in [
    "train",
    "validation",
    "test"
]:

    mask = (
        splits == split_name
    )

    print(
        f"\n{split_name.upper()}:",
        mask.sum()
    )

    unique, counts = (
        np.unique(
            y[mask],
            return_counts=True
        )
    )

    print(
        dict(
            zip(
                unique,
                counts
            )
        )
    )


# =========================================================
# SAVE FAILED ROWS
# =========================================================

if failed_rows:

    failed_df = pd.DataFrame(
        failed_rows
    )

    failed_df.to_csv(
        "results/"
        "market_sequence_failures.csv",
        index=False
    )


# =========================================================
# SAVE
# =========================================================

np.savez_compressed(

    OUTPUT_FILE,

    X_market=X_market,

    y=y,

    dates=dates,

    symbols=symbols,

    splits=splits,

    row_ids=row_ids
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nCompleted successfully.")