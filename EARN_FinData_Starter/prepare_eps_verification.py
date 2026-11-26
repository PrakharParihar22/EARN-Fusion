
import pandas as pd
from pathlib import Path

OUT = Path("outputs")

df = pd.read_csv(
    OUT / "eps_estimate_audit_PRELIMINARY.csv"
)

# Sort flagged events first
flags = [
    "zero_expected_eps",
    "large_eps_surprise",
    "large_relative_surprise"
]

df["needs_manual_review"] = df[flags].any(axis=1)

verification = df[
    [
        "symbol",
        "event_date",
        "actual_eps",
        "expected_eps",
        "eps_surprise_abs",
        "needs_manual_review"
    ]
].copy()

# Manual verification fields
verification["actual_eps_type"] = ""
verification["expected_eps_type"] = ""
verification["actual_eps_source"] = ""
verification["estimate_source"] = ""
verification["estimate_publication_date"] = ""
verification["pre_announcement_verified"] = False
verification["metric_consistency_verified"] = False
verification["verification_status"] = "Pending"

verification = verification.sort_values(
    ["needs_manual_review", "symbol", "event_date"],
    ascending=[False, True, True]
)

path = OUT / "eps_point_in_time_verification.csv"
verification.to_csv(path, index=False)

print("=== VERIFICATION WORKLIST ===")
print("Total records:", len(verification))
print(
    "Priority records:",
    verification["needs_manual_review"].sum()
)
print(
    "Point-in-time verified:",
    verification["pre_announcement_verified"].sum()
)

print("\n=== FIRST 10 RECORDS ===")
print(
    verification.head(10)[
        [
            "symbol", "event_date",
            "actual_eps", "expected_eps",
            "verification_status"
        ]
    ].to_string(index=False)
)

print("\nSaved:", path)
