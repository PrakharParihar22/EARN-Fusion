"""Section 5 & Section 6: Comprehensive Data Quality & Expectation-Variable Audit.

Reads completed repository datasets and verification outputs cleanly (zero mutation
of historical artifacts) and generates standardized audit CSVs and summary JSON
inside `final_research/results/` and `final_research/data_documentation/`.
"""

from __future__ import annotations

import json
import lzma
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EARN_DIR = ROOT / "EARN_FinData_Starter"
DATA_DIR = EARN_DIR / "data"
OUT_STEP = EARN_DIR / "outputs"
FR_RES = ROOT / "final_research" / "results"
FR_DOC = ROOT / "final_research" / "data_documentation"
FR_RES.mkdir(parents=True, exist_ok=True)
FR_DOC.mkdir(parents=True, exist_ok=True)


def audit_earnings_data() -> dict:
    earn_raw = pd.read_csv(DATA_DIR / "earnings_latest.csv", low_memory=False)
    earn_raw["symbol_clean"] = earn_raw["symbol"].astype(str).str.strip().str.upper()
    earn_raw["date_parsed"] = pd.to_datetime(earn_raw["date"], errors="coerce")
    earn_raw["eps_num"] = pd.to_numeric(earn_raw["eps"], errors="coerce")
    earn_raw["eps_est_num"] = pd.to_numeric(earn_raw["eps_est"], errors="coerce")

    dup_sym_date = int(earn_raw.duplicated(["symbol_clean", "date_parsed"], keep=False).sum())
    invalid_sym = int((~earn_raw["symbol_clean"].str.match(r"^[A-Z0-9.\-]+$", na=False)).sum())
    missing_date = int(earn_raw["date_parsed"].isna().sum())
    missing_actual_eps = int(earn_raw["eps_num"].isna().sum())
    missing_est_eps = int(earn_raw["eps_est_num"].isna().sum())
    missing_release = int(earn_raw["release_time"].isna().sum()) if "release_time" in earn_raw.columns else len(earn_raw)

    # Check post-2019 release_time missingness specifically
    post2019 = earn_raw[earn_raw["date_parsed"] >= pd.Timestamp("2020-01-01")]
    post2019_rel_missing = int(post2019["release_time"].isna().sum()) if "release_time" in post2019.columns else len(post2019)

    # Cross-check with SEC audited Track 2 dataset (step26/step27)
    s26 = pd.read_csv(OUT_STEP / "step26" / "sec_verified_earnings_audit.csv")
    s27_div = pd.read_csv(OUT_STEP / "step27" / "sec_gaap_divergence_summary.csv")
    s13_cons = pd.read_csv(OUT_STEP / "step13" / "consensus_sensitivity_AUDIT.csv")

    report = {
        "raw_rows": int(len(earn_raw)),
        "unique_symbols": int(earn_raw["symbol_clean"].nunique()),
        "date_min": str(earn_raw["date_parsed"].min().date()),
        "date_max": str(earn_raw["date_parsed"].max().date()),
        "duplicate_symbol_date_rows": dup_sym_date,
        "invalid_symbol_rows": invalid_sym,
        "missing_event_date_rows": missing_date,
        "missing_actual_eps_rows": missing_actual_eps,
        "missing_expected_eps_rows": missing_est_eps,
        "missing_release_time_rows": missing_release,
        "post2019_rows": int(len(post2019)),
        "post2019_missing_release_time_rows": post2019_rel_missing,
        "news47_audited_rows": int(len(s26)),
        "sec_8k_202_matched_news46": int(s26["sec_8k_202_found"].sum()) if "sec_8k_202_found" in s26.columns else None,
        "sec_timing_safe_news46": int(s26["sec_timing_safe_for_entry"].sum()) if "sec_timing_safe_for_entry" in s26.columns else None,
        "paired_nonnull_gaap_vs_kaggle_n": int(s27_div["count"].sum()) if "count" in s27_div.columns else None,
        "consensus_sensitivity_pilot_cases": int(len(s13_cons)),
    }
    pd.DataFrame([report]).to_csv(FR_RES / "dq_earnings_quality_report.csv", index=False)
    return report


def audit_stock_market_data() -> dict:
    prices_clean = pd.read_csv(OUT_STEP / "step22" / "news_universe_prices_clean.csv", low_memory=False)
    prices_clean["date"] = pd.to_datetime(prices_clean["date"], errors="coerce")
    s04_ext = pd.read_csv(OUT_STEP / "step04" / "extreme_price_changes.csv")
    s05_anom = pd.read_csv(OUT_STEP / "step05" / "price_anomalies.csv")
    s05_split = pd.read_csv(OUT_STEP / "step05" / "split_indicators.csv")

    dup_sym_date = int(prices_clean.duplicated(["symbol", "date"]).sum())
    ret_col = "split_corrected_return" if "split_corrected_return" in prices_clean.columns else "return"
    extreme_ret = int((prices_clean[ret_col].abs() > 0.50).sum())
    missing_vol = int(prices_clean["volume"].isna().sum()) if "volume" in prices_clean.columns else 0
    zero_vol = int((prices_clean["volume"] <= 0).sum()) if "volume" in prices_clean.columns else 0
    nonpositive_close = int((prices_clean["close"] <= 0).sum())

    # Check NPZ market sequences validity
    npz = np.load(OUT_STEP / "step24" / "multibackbone_event_features.npz", allow_pickle=True)
    X_seq = npz["X_market_seq"]
    valid_seq = npz["valid_seq"].astype(bool)

    report = {
        "clean_price_rows_news47": int(len(prices_clean)),
        "clean_price_symbols": int(prices_clean["symbol"].nunique()),
        "date_min": str(prices_clean["date"].min().date()),
        "date_max": str(prices_clean["date"].max().date()),
        "duplicate_symbol_date": dup_sym_date,
        "nonpositive_close_rows": nonpositive_close,
        "missing_volume_rows": missing_vol,
        "zero_volume_rows": zero_vol,
        "extreme_daily_return_gt50pct": extreme_ret,
        "legacy_step04_extreme_flags": int(len(s04_ext)),
        "legacy_step05_price_anomalies": int(len(s05_anom)),
        "legacy_step05_split_events": int(len(s05_split)),
        "npz_market_seq_total": int(len(X_seq)),
        "npz_market_seq_valid": int(valid_seq.sum()),
        "npz_market_seq_nonfinite_valid": int((~np.isfinite(X_seq[valid_seq])).sum()),
    }
    pd.DataFrame([report]).to_csv(FR_RES / "dq_stock_market_quality_report.csv", index=False)
    return report


def audit_financial_news_data() -> dict:
    # 1. Raw archive statistics (2017-2020 compressed JSON)
    raw_yearly = []
    for yr in [2017, 2018, 2019, 2020]:
        p = DATA_DIR / "historical_news" / f"{yr}_processed.json.xz"
        with lzma.open(p, "rt", encoding="utf-8") as f:
            arr = json.load(f)
        raw_yearly.append({"year": yr, "raw_articles": len(arr)})
    pd.DataFrame(raw_yearly).to_csv(FR_RES / "dq_news_raw_yearly_counts.csv", index=False)

    # 2. Matched classified news across News47 (step22)
    news_cls = pd.read_csv(OUT_STEP / "step22" / "all_news_classified_2017_2020.csv")
    news_cls["publish_date"] = pd.to_datetime(news_cls["publish_date"], errors="coerce")
    news_cls["year"] = news_cls["publish_date"].dt.year

    dup_sym_date_title = int(news_cls.duplicated(["symbol", "publish_date", "title"]).sum())
    missing_ts = int(news_cls["publish_date"].isna().sum())

    # Relevance breakdown
    rel_counts = news_cls["predicted_label"].value_counts().rename_axis("label").reset_index(name="count")
    rel_counts["pct"] = (rel_counts["count"] / len(news_cls) * 100.0).round(2)
    rel_counts.to_csv(FR_RES / "dq_news_relevance_audit.csv", index=False)

    # Company-wise coverage
    events = pd.read_csv(OUT_STEP / "step23" / "audited_news_aligned_events.csv")
    comp_news = (
        news_cls.assign(is_direct=(news_cls["predicted_label"] == "DIRECT").astype(int))
        .groupby("symbol")
        .agg(
            matched_articles=("title", "size"),
            direct_articles=("is_direct", "sum"),
            first_news=("publish_date", "min"),
            last_news=("publish_date", "max"),
        )
        .reset_index()
    )
    comp_ev = (
        events.groupby("symbol")
        .agg(
            total_events=("event_date", "size"),
            events_with_all30d=("has_all_news_30d", "sum"),
            events_with_direct30d=("has_direct_news_30d", "sum"),
            events_with_direct7d=("has_direct_news_7d", "sum"),
        )
        .reset_index()
    )
    comp_full = comp_ev.merge(comp_news, on="symbol", how="left").sort_values("events_with_direct30d", ascending=False)
    comp_full.to_csv(FR_RES / "dq_news_company_coverage_report.csv", index=False)

    # Year-wise coverage
    yr_news = (
        news_cls.assign(is_direct=(news_cls["predicted_label"] == "DIRECT").astype(int))
        .groupby("year")
        .agg(matched_articles=("title", "size"), direct_articles=("is_direct", "sum"))
        .reset_index()
    )
    yr_news.to_csv(FR_RES / "dq_news_year_coverage_report.csv", index=False)

    # Missing-news & final eligibility report across splits
    elig = (
        events.groupby("split")
        .agg(
            total_events=("event_date", "size"),
            missing_all_30d=("has_all_news_30d", lambda s: int((~s.astype(bool)).sum())),
            eligible_all_30d=("has_all_news_30d", lambda s: int(s.astype(bool).sum())),
            eligible_relevant_30d=("has_relevant_news_30d", lambda s: int(s.astype(bool).sum())),
            eligible_direct_30d=("has_direct_news_30d", lambda s: int(s.astype(bool).sum())),
            eligible_direct_7d=("has_direct_news_7d", lambda s: int(s.astype(bool).sum())),
        )
        .reset_index()
    )
    elig.to_csv(FR_RES / "dq_news_final_eligibility_report.csv", index=False)

    # Verify early step19 baseline (40-stock archive audit) for completeness
    s19 = pd.read_csv(OUT_STEP / "step19" / "event_news_alignment_AUDIT.csv")
    summary = {
        "raw_articles_2017_2020": int(sum(x["raw_articles"] for x in raw_yearly)),
        "classified_ticker_matches": int(len(news_cls)),
        "matched_companies": int(news_cls["symbol"].nunique()),
        "duplicate_sym_date_title_matches": dup_sym_date_title,
        "missing_publish_date": missing_ts,
        "direct_count": int((news_cls["predicted_label"] == "DIRECT").sum()),
        "direct_pct": round(float((news_cls["predicted_label"] == "DIRECT").mean() * 100.0), 2),
        "events_total_news47": int(len(events)),
        "events_missing_any_30d_news": int((~events["has_all_news_30d"].astype(bool)).sum()),
        "events_with_direct_30d": int(events["has_direct_news_30d"].sum()),
        "events_with_direct_7d": int(events["has_direct_news_7d"].sum()),
        "legacy_step19_events": int(len(s19)),
    }
    pd.DataFrame([summary]).to_csv(FR_RES / "dq_news_summary.csv", index=False)
    return summary


def build_expectation_variable_classification() -> list[dict]:
    rows = [
        {"variable": "pit_eps_last", "classification": "Derived from reported financial information", "pit_status": "Verified point-in-time (filed_date < cutoff_date)", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip (US-GAAP)"},
        {"variable": "pit_eps_expected_srw", "classification": "Derived from reported financial information", "pit_status": "Verified point-in-time (EPS_{q-4} proxy; NOT analyst consensus)", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "pit_eps_yoy_diff", "classification": "Derived from reported financial information", "pit_status": "Verified point-in-time (filed_date < cutoff_date)", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "pit_eps_sue_4q", "classification": "Derived from reported financial information", "pit_status": "Verified point-in-time (rolling >=8q history strictly prior)", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "pit_rev_yoy_growth", "classification": "Derived from reported financial information", "pit_status": "Verified point-in-time (filed_date < cutoff_date)", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "pit_net_margin", "classification": "Derived from reported financial information", "pit_status": "Verified point-in-time (strictly matched period_end & filed_date < cutoff_date)", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "pit_days_since_filing", "classification": "Verified point-in-time", "pit_status": "Verified calendar staleness relative to SEC filed_date", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "sec_release_session", "classification": "Verified point-in-time", "pit_status": "Verified Form 8-K Item 2.02 UTC acceptanceDateTime -> US/Eastern", "pre_announcement_allowed": False, "post_announcement_allowed": True, "source": "SEC EDGAR submissions.zip"},
        {"variable": "hist_4q_abs_move", "classification": "Verified point-in-time", "pit_status": "Verified strictly prior quarter realized announcement volatility", "pre_announcement_allowed": True, "post_announcement_allowed": True, "source": "stock_prices_latest.csv + SEC 8-K dates"},
        {"variable": "imm_return / imm_abs_return", "classification": "Verified point-in-time (post-event only)", "pit_status": "Realized immediate reaction; masked (0) pre-announcement, observed post-announcement", "pre_announcement_allowed": False, "post_announcement_allowed": True, "source": "stock_prices_latest.csv"},
        {"variable": "post_xbrl_surprise", "classification": "Derived from reported financial information", "pit_status": "Observed ONLY if XBRL 10-Q/K filed_date <= post-reaction close date (rare intraday/same-day)", "pre_announcement_allowed": False, "post_announcement_allowed": True, "source": "SEC EDGAR companyfacts.zip"},
        {"variable": "kaggle_eps_est", "classification": "Historical but not point-in-time verified", "pit_status": "Quarantined: lacks consensus date stamp & GAAP/Non-GAAP indicator", "pre_announcement_allowed": False, "post_announcement_allowed": False, "source": "Kaggle earnings_latest.csv (quarantined)"},
        {"variable": "kaggle_actual_eps", "classification": "Historical but not point-in-time verified", "pit_status": "Quarantined: matches SEC GAAP within $0.02 on only 34.55% (415/1,201) paired rows", "pre_announcement_allowed": False, "post_announcement_allowed": False, "source": "Kaggle earnings_latest.csv (quarantined)"},
        {"variable": "analyst_consensus_pit_snapshot", "classification": "Unavailable", "pit_status": "Requires proprietary IBES/FactSet/Zacks historical snapshot feed", "pre_announcement_allowed": False, "post_announcement_allowed": False, "source": "External vendor blocker"},
        {"variable": "management_guidance_and_revisions", "classification": "Unavailable", "pit_status": "Not available in local Kaggle, Reuters, or SEC bulk JSON archives", "pre_announcement_allowed": False, "post_announcement_allowed": False, "source": "External vendor blocker"},
    ]
    pd.DataFrame(rows).to_csv(FR_RES / "expectation_variable_classification.csv", index=False)
    return rows


def main():
    e_rep = audit_earnings_data()
    m_rep = audit_stock_market_data()
    n_rep = audit_financial_news_data()
    exp_rows = build_expectation_variable_classification()
    summary = {
        "earnings": e_rep,
        "market": m_rep,
        "news": n_rep,
        "expectation_variables_classified": len(exp_rows),
    }
    (FR_RES / "data_quality_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
