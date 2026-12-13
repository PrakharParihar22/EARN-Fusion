
import pandas as pd
import numpy as np
from pathlib import Path

SOURCE = Path(
    "outputs/step10/eps_features_PRELIMINARY.csv"
)
OUT = Path("outputs/step11")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE, low_memory=False)

df["event_date"] = pd.to_datetime(
    df["event_date"], errors="coerce"
)

df["symbol"] = df["symbol"].str.upper()

# Check unique event keys
if df.duplicated(["symbol", "event_date"]).any():
    raise ValueError("Duplicate company/date events")

# Require expected audit fields
required = [
    "eps", "eps_est",
    "near_zero_estimate",
    "large_absolute_surprise",
    "feature_needs_review"
]
if not set(required).issubset(df.columns):
    raise ValueError("Missing Step 10 audit fields")

# Reliable boolean conversion after CSV reload
for col in [
    "near_zero_estimate",
    "large_absolute_surprise",
    "feature_needs_review"
]:
    df[col] = (
        df[col].astype(str).str.lower() == "true"
    )

# Assign verification priority
df["verification_priority"] = "standard"

df.loc[
    df["feature_needs_review"],
    "verification_priority"
] = "high"

# Prepare every event for potential verification
df["estimate_evidence_url"] = ""
df["estimate_publication_date"] = ""
df["estimate_source"] = ""
df["estimate_basis"] = ""
df["actual_evidence_url"] = ""
df["actual_basis"] = ""
df["release_evidence_url"] = ""
df["verified_release_timestamp"] = ""
df["verification_notes"] = ""
df["verification_status"] = "pending"

# Build a small pilot:
# all high-priority events, plus one non-flagged
# observation per company when available.
high = df[
    df["verification_priority"] == "high"
].copy()

standard = df[
    df["verification_priority"] == "standard"
].copy()

sample = (
    standard.sort_values(
        ["symbol", "event_date"]
    )
    .groupby("symbol", group_keys=False)
    .head(1)
)

pilot = pd.concat(
    [high, sample], ignore_index=True
).drop_duplicates(
    ["symbol", "event_date"]
)

pilot = pilot.sort_values(
    ["verification_priority", "symbol", "event_date"],
    ascending=[True, True, True]
)

cols = [
    "symbol",
    "event_date",
    "split",
    "eps",
    "eps_est",
    "eps_surprise_absolute",
    "near_zero_estimate",
    "large_absolute_surprise",
    "verification_priority",
    "estimate_evidence_url",
    "estimate_publication_date",
    "estimate_source",
    "estimate_basis",
    "actual_evidence_url",
    "actual_basis",
    "release_evidence_url",
    "verified_release_timestamp",
    "verification_notes",
    "verification_status"
]

df[cols].to_csv(
    OUT / "all_eps_verification_worklist.csv",
    index=False
)

pilot[cols].to_csv(
    OUT / "pilot_eps_verification_worklist.csv",
    index=False
)

print("\n=== STEP 11: EPS VERIFICATION WORKLIST ===")
print("Total events:", len(df))
print("Companies:", df["symbol"].nunique())
print("High-priority events:", len(high))
print("Pilot events:", len(pilot))

print("\n=== HIGH-PRIORITY EVENTS ===")
print(
    high[
        [
            "symbol",
            "event_date",
            "eps",
            "eps_est",
            "eps_surprise_absolute",
            "near_zero_estimate",
            "large_absolute_surprise"
        ]
    ].to_string(index=False)
)

print("\n=== PILOT COMPANY COVERAGE ===")
print(pilot["symbol"].value_counts().to_string())

print("\n=== VERIFICATION STATUS ===")
print(pilot["verification_status"].value_counts())

print("\nFiles saved in:", OUT.resolve())
print("No events have been independently verified.")
print("Original data has not been modified.")
