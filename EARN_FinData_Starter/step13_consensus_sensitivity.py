
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("outputs/step13")
OUT.mkdir(parents=True, exist_ok=True)

source = pd.read_csv(
    "outputs/step12/pilot_evidence_candidates.csv"
)

source["event_date"] = pd.to_datetime(
    source["event_date"]
).dt.strftime("%Y-%m-%d")

# Preserve earlier historical candidates.
records = []

for _, row in source.iterrows():
    if pd.notna(row.get("source_estimate_eps")):
        records.append({
            "symbol": row["symbol"],
            "event_date": row["event_date"],
            "source": row["source_name"],
            "estimate_eps": row["source_estimate_eps"],
            "publication_date": "",
            "evidence_url": row["source_url"],
            "timing_status": "post_or_same_day",
            "basis_verified": False,
        })

# New independently dated candidate.
records.append({
    "symbol": "TSLA",
    "event_date": "2019-04-24",
    "source": "TheStreet / FactSet",
    "estimate_eps": -0.99,
    "publication_date": "2019-04-23",
    "evidence_url": (
        "https://www.thestreet.com/technology/"
        "tesla-reports-earnings-on-wednesday-"
        "what-to-watch-14933615"
    ),
    "timing_status": "dated_pre_announcement",
    "basis_verified": False,
})

evidence = pd.DataFrame(records)

base = source[
    ["symbol", "event_date", "eps", "eps_est"]
].drop_duplicates(
    ["symbol", "event_date"]
)

comparison = evidence.merge(
    base,
    on=["symbol", "event_date"],
    how="left",
    validate="many_to_one"
)

comparison["kaggle_surprise"] = (
    comparison["eps"] - comparison["eps_est"]
)

comparison["candidate_surprise"] = (
    comparison["eps"] - comparison["estimate_eps"]
)

comparison["surprise_magnitude_change"] = (
    comparison["candidate_surprise"]
    - comparison["kaggle_surprise"]
)

comparison["surprise_sign_changed"] = (
    np.sign(comparison["kaggle_surprise"])
    != np.sign(comparison["candidate_surprise"])
)

# No source combination is automatically certified.
comparison["strict_eligible"] = False

print("=== STEP 13: CONSENSUS SENSITIVITY ===")
print("Evidence records:", len(comparison))

print("\n=== COMPARISON ===")
print(comparison[[
    "symbol",
    "event_date",
    "source",
    "eps_est",
    "estimate_eps",
    "kaggle_surprise",
    "candidate_surprise",
    "surprise_sign_changed",
    "timing_status"
]].to_string(index=False))

print("\n=== SUMMARY ===")
print(
    "Dated pre-announcement candidates:",
    int(
        (
            comparison["timing_status"]
            == "dated_pre_announcement"
        ).sum()
    )
)

print(
    "Surprise-sign changes:",
    int(comparison["surprise_sign_changed"].sum())
)

print(
    "Strict eligible:",
    int(comparison["strict_eligible"].sum())
)

comparison.to_csv(
    OUT / "consensus_sensitivity_AUDIT.csv",
    index=False
)

print("\nSaved:", OUT.resolve())
print("No original values modified.")
