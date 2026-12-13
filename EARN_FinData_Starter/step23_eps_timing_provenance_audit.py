import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S38 = ROOT / "outputs" / "step22"
OUT = ROOT / "outputs" / "step23"
OUT.mkdir(parents=True, exist_ok=True)

events = pd.read_csv(S38 / "news_aligned_earnings_events.csv")
prices = pd.read_csv(S38 / "news_universe_prices_clean.csv", low_memory=False)
news = pd.read_csv(S38 / "all_news_classified_2017_2020.csv")

events["event_date"] = pd.to_datetime(events["event_date"])
events["entry_date"] = pd.to_datetime(events["entry_date"])
events["exit_date"] = pd.to_datetime(events["exit_date"])
prices["date"] = pd.to_datetime(prices["date"])

# 1. Release-time & timing-safety audit
events["entry_strictly_after_event"] = events["entry_date"] > events["event_date"]
events["exit_strictly_after_entry"] = events["exit_date"] > events["entry_date"]
events["has_known_release_time"] = events["release_time"].isin(["pre", "post"])

# Join entry/exit price integrity flags
p_flags = prices[["symbol", "date", "vendor_disagreement", "extreme_after_correction", "split_coefficient"]].copy()
p_flags["split_day"] = p_flags["split_coefficient"].notna() & ~np.isclose(p_flags["split_coefficient"], 1.0)

events = events.merge(
    p_flags.rename(columns={
        "date": "exit_date",
        "vendor_disagreement": "exit_vendor_disagreement",
        "extreme_after_correction": "exit_extreme_return",
        "split_day": "exit_split_day",
    })[["symbol", "exit_date", "exit_vendor_disagreement", "exit_extreme_return", "exit_split_day"]],
    on=["symbol", "exit_date"],
    how="left",
)

# 2. EPS numerical quality audit (mirroring Step 10)
events["missing_eps"] = events[["actual_eps", "expected_eps"]].isna().any(axis=1)
events["near_zero_estimate"] = events["expected_eps"].abs() < 0.01
events["large_absolute_surprise"] = events["eps_surprise_abs"].abs() > 2.0
events["eps_needs_review"] = (
    events["missing_eps"] | events["near_zero_estimate"] | events["large_absolute_surprise"]
)
events["timing_and_price_clean"] = (
    events["entry_strictly_after_event"]
    & events["exit_strictly_after_entry"]
    & (~events["exit_split_day"].fillna(False))
    & (events["exit_vendor_disagreement"].fillna(0.0) <= 0.05)
)

events.to_csv(OUT / "audited_news_aligned_events.csv", index=False)

# Summary table
summary = {
    "total_events": len(events),
    "unique_symbols": int(events["symbol"].nunique()),
    "events_2017_2020": int(((events["entry_date"] >= "2017-01-01") & (events["entry_date"] <= "2020-12-31")).sum()),
    "known_release_time_count": int(events["has_known_release_time"].sum()),
    "known_release_time_pct": round(float(events["has_known_release_time"].mean() * 100), 2),
    "pre_release_count": int((events["release_time"] == "pre").sum()),
    "post_release_count": int((events["release_time"] == "post").sum()),
    "unknown_release_count": int((events["release_time"] == "unknown").sum()),
    "entry_strictly_after_event_pct": round(float(events["entry_strictly_after_event"].mean() * 100), 2),
    "timing_and_price_clean_count": int(events["timing_and_price_clean"].sum()),
    "timing_and_price_clean_pct": round(float(events["timing_and_price_clean"].mean() * 100), 2),
    "missing_eps_count": int(events["missing_eps"].sum()),
    "near_zero_estimate_count": int(events["near_zero_estimate"].sum()),
    "large_absolute_surprise_count": int(events["large_absolute_surprise"].sum()),
    "eps_needs_review_count": int(events["eps_needs_review"].sum()),
    "eps_needs_review_pct": round(float(events["eps_needs_review"].mean() * 100), 2),
    "point_in_time_eps_verified_count": int(events["point_in_time_verified"].sum()),
}
pd.DataFrame([summary]).to_csv(OUT / "eps_timing_provenance_summary.csv", index=False)

# Split breakdown
split_tbl = (
    events.groupby("split")
    .agg(
        total_events=("symbol", "size"),
        timing_price_clean=("timing_and_price_clean", "sum"),
        known_release_time=("has_known_release_time", "sum"),
        eps_needs_review=("eps_needs_review", "sum"),
        has_all_news_30d=("has_all_news_30d", "sum"),
        has_direct_news_30d=("has_direct_news_30d", "sum"),
        has_all_news_7d=("has_all_news_7d", "sum"),
        has_direct_news_7d=("has_direct_news_7d", "sum"),
        up_rate=("post_event_direction", "mean"),
    )
    .reset_index()
)
split_tbl.to_csv(OUT / "split_provenance_breakdown.csv", index=False)

print("=== STEP 23: EPS & TIMING PROVENANCE AUDIT ===")
for k, v in summary.items():
    print(f"  {k}: {v}")
print("\n=== SPLIT BREAKDOWN ===")
print(split_tbl.to_string(index=False))
