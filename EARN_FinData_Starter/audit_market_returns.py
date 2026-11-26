
import pandas as pd

file = "outputs/earnings_timing_aware_PRELIMINARY.csv"
df = pd.read_csv(file)

valid = df.dropna(subset=["reaction_return"]).copy()

print("\n=== DATASET SUMMARY ===")
print("Total events:", len(df))
print("Valid events:", len(valid))

print("\n=== EXTREME RETURNS (>20%) ===")
extreme = valid[
    valid["reaction_return"].abs() > 0.20
].copy()

print("Number of extreme events:", len(extreme))

columns = [
    "symbol",
    "event_date",
    "release_time",
    "previous_close",
    "event_close",
    "next_close",
    "reaction_return"
]

if not extreme.empty:
    print(
        extreme[columns].sort_values(
            "reaction_return",
            key=abs,
            ascending=False
        ).to_string(index=False)
    )

print("\n=== COMPANY-WISE STATISTICS ===")
print(
    valid.groupby("symbol")["reaction_return"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(4)
)

print("\n=== RETURN QUANTILES ===")
print(
    valid["reaction_return"].quantile(
        [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    )
)

# Flag unusually large reactions for investigation.
# These are not automatically erroneous.
df["requires_price_review"] = (
    df["reaction_return"].abs() > 0.20
)

df.to_csv(
    "outputs/earnings_price_audit_PRELIMINARY.csv",
    index=False
)

print("\nPrice audit file saved.")
print("NOTE: Outliers are flagged, not deleted.")

