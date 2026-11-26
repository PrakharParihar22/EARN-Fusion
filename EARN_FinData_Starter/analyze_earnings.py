
import pandas as pd
import numpy as np

file = "outputs/earn_events_PRELIMINARY_NOT_FOR_FINAL_TRAINING.csv"
df = pd.read_csv(file)

# Classify earnings surprises
df["surprise_category"] = np.select(
    [
        df["eps_surprise_abs"] > 0,
        df["eps_surprise_abs"] < 0
    ],
    ["Positive Surprise", "Negative Surprise"],
    default="Met Expectations"
)

print("\n=== EARNINGS SURPRISE DISTRIBUTION ===")
print(df["surprise_category"].value_counts())

print("\n=== STOCK MOVEMENT DISTRIBUTION ===")
print(df["stock_direction"].value_counts())

print("\n=== SURPRISE VS STOCK MOVEMENT ===")
print(pd.crosstab(
    df["surprise_category"],
    df["stock_direction"],
    rownames=["Earnings Surprise"],
    colnames=["Stock Direction"]
))

print("\n=== UPWARD MOVEMENT RATE ===")
print(
    df.groupby("surprise_category")["stock_direction"]
    .mean().mul(100).round(2)
)

print("\n=== CORRELATION ===")
print(
    df[["eps_surprise_abs", "post_event_return"]]
    .corr()
)

print("\n=== COMPANY-WISE ANALYSIS ===")
print(
    df.groupby("symbol")
    .agg(
        events=("symbol", "size"),
        avg_surprise=("eps_surprise_abs", "mean"),
        avg_return=("post_event_return", "mean"),
        upward_rate=("stock_direction", "mean")
    ).round(4)
)
