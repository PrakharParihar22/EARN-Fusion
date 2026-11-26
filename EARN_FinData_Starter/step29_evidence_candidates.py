
import pandas as pd
from pathlib import Path

OUT = Path("outputs/step29")
OUT.mkdir(parents=True, exist_ok=True)

source = Path(
    "outputs/step28/pilot_eps_verification_worklist.csv"
)

pilot = pd.read_csv(source, dtype={"symbol": str})
pilot["event_date"] = pd.to_datetime(
    pilot["event_date"], errors="coerce"
).dt.strftime("%Y-%m-%d")

# These values come from historical publications.
# They are evidence candidates, NOT verified
# point-in-time consensus observations.
evidence = [
    {
        "symbol": "GS",
        "event_date": "2013-01-16",
        "source_actual_eps": 5.60,
        "source_estimate_eps": 3.78,
        "source_name": "Goldman Sachs / RTTNews",
        "source_url": (
            "https://www.rttnews.com/2038211/"
            "goldman-sachs-q4-profit-jumps-quick-facts.aspx"
        ),
        "actual_basis_candidate": "diluted EPS",
        "estimate_vendor_candidate": "Thomson Reuters",
        "evidence_timing": "earnings_day_report",
    },
    {
        "symbol": "BIIB",
        "event_date": "2020-07-22",
        "source_actual_eps": 10.26,
        "source_estimate_eps": 8.03,
        "source_name": "Biogen SEC release / Reuters",
        "source_url": (
            "https://ca.investing.com/news/stock-market-news/"
            "biogen-profit-rises-32-on-demand-for-"
            "multiple-sclerosis-drug-2200992"
        ),
        "actual_basis_candidate": "non-GAAP diluted EPS",
        "estimate_vendor_candidate": "Refinitiv IBES",
        "evidence_timing": "earnings_day_report",
    },
    {
        "symbol": "TSLA",
        "event_date": "2019-04-24",
        "source_actual_eps": -2.90,
        "source_estimate_eps": -1.15,
        "source_name": "TechCrunch / FactSet",
        "source_url": (
            "https://techcrunch.com/2019/04/24/"
            "tesla-reports-702-million-loss-in-first-quarter/"
        ),
        "actual_basis_candidate": "adjusted EPS",
        "estimate_vendor_candidate": "FactSet",
        "evidence_timing": "post_announcement_report",
    }
]

evidence_df = pd.DataFrame(evidence)

result = pilot.merge(
    evidence_df,
    on=["symbol", "event_date"],
    how="left",
    validate="one_to_one"
)

# Compare estimates without replacing Kaggle data.
result["estimate_difference"] = (
    result["eps_est"]
    - result["source_estimate_eps"]
)

result["source_evidence_found"] = (
    result["source_url"].notna()
)

result["pre_announcement_verified"] = False
result["basis_consistency_verified"] = False
result["strict_eligible"] = False

result.to_csv(
    OUT / "pilot_evidence_candidates.csv",
    index=False
)

print("=== STEP 29: HISTORICAL EVIDENCE ===")
print("Pilot events:", len(result))
print(
    "Events with candidate sources:",
    int(result["source_evidence_found"].sum())
)

print("\n=== ESTIMATE COMPARISON ===")
print(
    result.loc[result["source_evidence_found"], [
        "symbol",
        "event_date",
        "eps_est",
        "source_estimate_eps",
        "estimate_difference"
    ]].to_string(index=False)
)

print("\nStrict eligible:", int(
    result["strict_eligible"].sum()
))

print("\nSaved to:", OUT.resolve())
print("Original EPS values unchanged.")
