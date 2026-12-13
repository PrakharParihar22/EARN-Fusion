# SEC EVENT VERIFICATION — Form 8-K Item 2.02, Timestamps & 1-to-1 Matching

**Verification Date:** 2026-12-06  
**Audited Code & Artifacts:** `EARN_FinData_Starter/step30_validation_calibrated_v2.py`, `final_research/experiments/02_build_track2_counterfactuals_and_dataset.py`, `outputs/step30/{scaled_ticker_cik_map.csv, step30_duplicate_summary.csv, step30_event_matching_duplicates_audit.csv, scaled_universe_summary_V2.csv, step30_pead_boundary_audit.csv}`, `final_research/results/earn_fusion_events_table.csv`.

---

## 1. Independent Verification of SEC Filing Rules

| Check | Code Evidence | Independent Result | Status |
|---|---|---|---|
| **Filing form restriction** | `step30_validation_calibrated_v2.py:92`: `if form not in {"8-K", "8-K/A"}: continue` | Strictly excludes `10-Q`/`10-K` periodic filings. | **VERIFIED** |
| **Item 2.02 restriction** | `step30_validation_calibrated_v2.py:96`: `if "2.02" not in it_str: continue`; `02_build_track2...py:198`: `is_202 = bool(r.get("sec_8k_202_found", False))` | Only Item `2.02` filings enter candidate pool. | **VERIFIED** |
| **UTC → US/Eastern session timing** | `step30_validation_calibrated_v2.py:53-67`: `pd.to_datetime(acc_str, utc=True).tz_convert(ZoneInfo("America/New_York"))`; `<09:30`=`pre`, `>=16:00`=`post`, intraday excluded (`100`). | Matches NYSE market open/close cutoff cleanly; ambiguous/intraday timestamps excluded (`sess in {"pre", "post"}`). | **VERIFIED** |
| **Duplicate filing deduplication** | `step30_validation_calibrated_v2.py:246-251`: `[-2, +3]` day window, min `day_dist` kept if `tie_n == 1`. `step30_event_matching_duplicates_audit.csv`: `68` rows / `34` `(symbol, filing_date)` pairs across `25` symbols; `ambiguous_equidistant_ties_rejected = 0`. `02_build_track2...py:201-205`: `seen_filings` skips `1` dup. | Zero duplicate `(symbol, filing_date)` or `(symbol, event_date)` in final `14,372` (`Step 30 V2`) and `1,773` (`EARN-Fusion`) tables. | **VERIFIED** |

---

## 2. Population Reconciliation Across Files (Why Counts Differ)

| Population Label | Firms | Events | Train / Val / Test | Root Cause Explanation |
|---|---|---|---|---|
| **Raw News47 Audit (`step22`)** | `47` | `2,031` | `1,578 / 186 / 267` | All Kaggle earnings events for `47` news-universe tickers (`2012–2021`). |
| **Step 26 CIK & SEC Map (`sec_verified_earnings_audit.csv`)** | `47` (`46` CIKs) | `2,031` (`1,799` Item 2.02 matched; `1,778` pre/post across `42` firms) | — | `SQ` lacks CIK; foreign issuers `BABA`, `NIO`, `SHOP` file `6-K`/`20-F` (no Item `2.02`); `XOM` had `sec_8k_202_found == False`. |
| **Step 30 V2 Scaled All364** (`scaled_universe_summary_V2.csv`) | `364` *(out of `406` mapped CIKs)* | `14,372` *(from `14,510` matches → `14,476` 1-to-1 → `-79` market/anomaly drops → `-25` `beyond_market_obs_dropped`)* | `11,183 / 1,278 / 1,911` | Canonical 1-to-1 Item `2.02` scaled benchmark (`abs(ret_imm) <= 0.35`, consecutive trading gap `<= 5d`, `+6` post-trading bars). |
| **Step 30 V2 News46 Subgroup** (`scaled_universe_summary_V2.csv`) | `42` active *(labeled `is_news46` via `46`-ticker CIK mask)* | `1,774` | `1,383 / 159 / 232` | Same `News46` filter inside `step30_validation_calibrated_v2.py`; `4` CIK tickers (`BABA`, `NIO`, `SHOP`, `XOM`) yield zero Item `2.02` events. |
| **EARN-Fusion Neural Corpus** (`earn_fusion_events_table.csv`) | **`42`** *(IMPORTANT CORRECTION vs. "`46`" written in manuscript/README)* | `1,773` | `1,383 / 159 / 231` | Requires `i_pre >= 19` (`20`-day pre-event LSTM history), dropping `1` test event relative to Step 30 V2 News46 (`232 -> 231`), leaving **42 active firms**. |

> **Discrepancy Caught:** Existing `manuscript.tex` (Abstract & Table 1) and `README.md` describe the `1,773`-event `EARN-Fusion` corpus as spanning `"46 firms"`. Independent verification on `earn_fusion_events_table.csv` proves it actually contains **`42` unique symbols** (`BABA`, `NIO`, `SHOP`, `SQ`, `XOM` have zero Item 2.02 events in this corpus). Must be corrected in Task 6.
