from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import sys

# =========================================================
# SETTINGS
# =========================================================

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

TARGET = "NextDayTrend"


# =========================================================
# INPUT
# =========================================================

if len(sys.argv) < 2:
    print(
        'Usage: python experiments/04_prepare_market_sequences.py '
        '"PATH_TO_AAPL_FOLDER"'
    )
    sys.exit()

raw_dir = Path(sys.argv[1])

stock_files = list(raw_dir.glob("stocks_ts_*.csv"))

if not stock_files:
    raise FileNotFoundError("Stock dataset not found.")

stock_path = stock_files[0]

print("\nUsing:")
print(stock_path)


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(stock_path)

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df = df.sort_values("date").reset_index(drop=True)

print("\nOriginal shape:")
print(df.shape)

print("\nOriginal date range:")
print(df["date"].min(), "to", df["date"].max())


# =========================================================
# IMPORTANT: REMOVE FUTURE INFORMATION
# =========================================================
#
# We DO NOT use:
#
# NextDayClose
# PrevDayClose
# NextDayTrend as a feature
# PrevDayTrend
#
# NextDayTrend is TARGET ONLY.
#

required = FEATURES + [TARGET, "date"]

clean = df[required].copy()

print("\nMissing before cleaning:")
print(clean.isnull().sum())


# =========================================================
# REMOVE ROWS WITH INVALID TECHNICAL INDICATORS
# =========================================================

clean = clean.dropna().reset_index(drop=True)

clean[TARGET] = clean[TARGET].astype(int)

print("\nAfter removing missing values:")
print(clean.shape)

print("\nClean date range:")
print(
    clean["date"].min(),
    "to",
    clean["date"].max()
)

print("\nTarget distribution:")
print(
    clean[TARGET]
    .value_counts()
    .sort_index()
)


# =========================================================
# CHRONOLOGICAL SPLIT
# =========================================================
#
# 70% train
# 15% validation
# 15% test
#

n = len(clean)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = clean.iloc[:train_end].copy()
val_df = clean.iloc[train_end:val_end].copy()
test_df = clean.iloc[val_end:].copy()

print("\n================================")
print("CHRONOLOGICAL SPLIT")
print("================================")

print(
    "Train:",
    len(train_df),
    train_df["date"].min(),
    "to",
    train_df["date"].max()
)

print(
    "Validation:",
    len(val_df),
    val_df["date"].min(),
    "to",
    val_df["date"].max()
)

print(
    "Test:",
    len(test_df),
    test_df["date"].min(),
    "to",
    test_df["date"].max()
)


# =========================================================
# SCALER
# =========================================================
#
# CRITICAL:
# Fit scaler ONLY on training data.
#

scaler = StandardScaler()

scaler.fit(
    train_df[FEATURES]
)

scaled_features = scaler.transform(
    clean[FEATURES]
)

scaled_df = pd.DataFrame(
    scaled_features,
    columns=FEATURES
)

scaled_df["date"] = clean["date"].values
scaled_df[TARGET] = clean[TARGET].values


# =========================================================
# CREATE LSTM SEQUENCES
# =========================================================

X = []
y = []
dates = []

for i in range(LOOKBACK - 1, len(scaled_df)):

    start = i - LOOKBACK + 1
    end = i + 1

    sequence = scaled_df.iloc[
        start:end
    ][FEATURES].values

    target = scaled_df.iloc[i][TARGET]
    target_date = scaled_df.iloc[i]["date"]

    X.append(sequence)
    y.append(target)
    dates.append(target_date)


X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
dates = np.array(
    pd.to_datetime(dates),
    dtype="datetime64[ns]"
)

print("\n================================")
print("SEQUENCES")
print("================================")

print("Lookback:", LOOKBACK)

print("X shape:")
print(X.shape)

print("y shape:")
print(y.shape)

print("dates shape:")
print(dates.shape)

print("\nExample sequence dimensions:")
print(
    LOOKBACK,
    "days x",
    len(FEATURES),
    "features"
)


# =========================================================
# SPLIT SEQUENCES BY ORIGINAL DATE BOUNDARIES
# =========================================================

train_last_date = train_df["date"].max()
val_last_date = val_df["date"].max()

train_mask = dates <= np.datetime64(train_last_date)

val_mask = (
    (dates > np.datetime64(train_last_date))
    &
    (dates <= np.datetime64(val_last_date))
)

test_mask = dates > np.datetime64(val_last_date)

X_train = X[train_mask]
y_train = y[train_mask]
dates_train = dates[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]
dates_val = dates[val_mask]

X_test = X[test_mask]
y_test = y[test_mask]
dates_test = dates[test_mask]


print("\n================================")
print("FINAL SEQUENCE SPLITS")
print("================================")

print(
    "Train:",
    X_train.shape,
    y_train.shape
)

print(
    "Validation:",
    X_val.shape,
    y_val.shape
)

print(
    "Test:",
    X_test.shape,
    y_test.shape
)


# =========================================================
# SAVE
# =========================================================

processed_dir = Path("data/processed")

processed_dir.mkdir(
    parents=True,
    exist_ok=True
)

np.savez(
    processed_dir / "aapl_market_sequences.npz",

    X_train=X_train,
    y_train=y_train,
    dates_train=dates_train,

    X_val=X_val,
    y_val=y_val,
    dates_val=dates_val,

    X_test=X_test,
    y_test=y_test,
    dates_test=dates_test
)

joblib.dump(
    scaler,
    processed_dir / "aapl_market_scaler.pkl"
)

clean.to_csv(
    processed_dir /
    "aapl_market_clean.csv",
    index=False
)


# =========================================================
# SUMMARY
# =========================================================

print("\nSaved:")

print(
    processed_dir /
    "aapl_market_sequences.npz"
)

print(
    processed_dir /
    "aapl_market_scaler.pkl"
)

print(
    processed_dir /
    "aapl_market_clean.csv"
)

print("\nPreparation complete.")