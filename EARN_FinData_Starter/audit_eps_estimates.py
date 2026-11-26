
import pandas as pd
import numpy as np
from pathlib import Path

path = Path("outputs/earnings_price_audit_PRELIMINARY.csv")
df = pd.read_csv(path)

print("=== EPS ESTIMATE QUALITY AUDIT ===")

print("\nTotal events:", len(df))

print("\n=== MISSING EPS VALUES ===")
print(df[["actual_eps", "expected_eps"]].isna().sum())

print("\n=== EPS SUMMARY ===")
print(df[["actual_eps", "expected_eps", "eps_surprise_abs"]]
      .describe().round(4))

# Identify suspicious or unusual values for manual review
df["zero_expected_eps"] = df["expected_eps"].eq(0)

df["large_eps_surprise"] = (
    df["eps_surprise_abs"].abs() > 2
)

df["large_relative_surprise"] = (
    df["eps_surprise_scaled"].abs() > 5
)

print("\n=== QUALITY FLAGS ===")
for column in [
    "zero_expected_eps",
    "large_eps_surprise",
    "large_relative_surprise"
]:
    print(column, ":", int(df[column].sum()))

print("\n=== EVENTS NEEDING MANUAL REVIEW ===")
flagged = df[
    df[
        [
            "zero_expected_eps",
            "large_eps_surprise",
            "large_relative_surprise"
        ]
    ].any(axis=1)
]

print(
    flagged[
        [
            "symbol", "event_date",
            "actual_eps", "expected_eps",
            "eps_surprise_abs"
        ]
    ].to_string(index=False)
)

# These flags identify numerical anomalies only.
# They cannot establish whether analyst estimates
# were historically available before earnings releases.

df["point_in_time_verified"] = False

output = Path("outputs/eps_estimate_audit_PRELIMINARY.csv")
df.to_csv(output, index=False)

print("\nSaved:", output)
print("Point-in-time estimates still require independent verification.")
