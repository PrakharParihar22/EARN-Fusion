# LEAKAGE & TEMPORAL VALIDATION — PEAD, Splits, Market Sequences & XBRL Cutoffs

**Verification Date:** 2026-12-06  
**Audited Code & Data:** `final_research/src/data_utils.py`, `02_build_track2_counterfactuals_and_dataset.py`, `step30_validation_calibrated_v2.py`, `final_research/results/earn_fusion_events_table.csv`, `earn_fusion_dataset.npz`, `outputs/step30/step30_pead_boundary_audit.csv`.

---

## 1. Chronological Split & PEAD Boundary Verification

| Check | Independent Observation | Status |
|---|---|---|
| **Train date range** | `n = 1,383`, min = `2009-05-06`, max = `2018-12-18` (strictly `< 2019-01-01`). | **VERIFIED** |
| **Validation date range** | `n = 159`, min = `2019-01-14`, max = `2019-12-18` (strictly `[2019-01-01, 2020-01-01)`). | **VERIFIED** |
| **Test date range** | `n = 231`, min = `2020-01-14`, max = `2021-05-27` (strictly `>= 2020-01-01`). | **VERIFIED** |
| **Immediate reaction alignment** | `pre_close_date < react_close_date` holds for **1,773 / 1,773 (`100%`)** events (`(post_row["date"] - pre_row["date"]).days <= 5`). | **VERIFIED** |
| **PEAD 5-day window (`t+1..t+5`)** | `react_close_date < pead_target_end_date` holds for **1,773 / 1,773 (`100%`)** events; independent boundary check confirms **`0` train crossings (`>= 2019-01-01`)** and **`0` validation crossings (`>= 2020-01-01`)** in both `earn_fusion_events_table.csv` and `step30_pead_boundary_audit.csv` (`all 1,773` `pead_split_safe == True`; last 2018 filing is `2018-12-18`, last 2019 filing is `2019-12-18`). | **VERIFIED** |

---

## 2. Market Sequence Construction Audit (Look-Ahead Resolution)

Previously, an early draft (`archive_drift_seq_leak/`) aligned Branch B's 20-day sequence using Step 24's `X_market_seq` (which ended at `step22` `entry_date` and leaked the reaction return, inflating `Market_LSTM` to `0.9789` AUC). Independent inspection of the final `earn_fusion_dataset.npz` and `02_build_track2_counterfactuals_and_dataset.py:224-228` confirms:
- **Pre-announcement sequence (`X_mkt_seq`, `(1773, 20, 4)`):** `stock.iloc[i_pre - 19 : i_pre + 1]`, strictly ending at `pre_close_date` **before** event arrival (`assert pre_row["date"] < post_row["date"]`).
  - Independent correlation between final day (`X_mkt_seq[:, -1, 0]`) and `return_1d` (`pre_row`): **`r = 1.00000`**.
  - Independent correlation between final day (`X_mkt_seq[:, -1, 0]`) and `imm_return` (`post_row`): **`r = -0.06243`** (zero event-day leakage).
- **Post-announcement sequence (`X_mkt_seq_post`, `(1773, 20, 4)`):** `stock.iloc[i_post - 19 : i_post + 1]`, used **exclusively** for post-announcement `PEAD_5d_Direction`.
  - Independent correlation between `X_mkt_seq_post[:, -1, 0]` and `imm_return`: **`r = 1.00000`** (as required when predicting at `react_close_date`).
- **Pre vs. Post feature masking (`03_train_and_evaluate_earn_fusion.py:296-308`):** Pre-announcement targets zero `X_rep`, zero `rep_avail`, and zero `sess_slot` (`is_post_session = 0.0`). Post-announcement `PEAD` enables `X_rep` and `sess_slot`.

---

## 3. News Cutoff, XBRL Cutoffs & Train-Only Transformations

- **News publication cutoff:** `02_build_track2...py:158,261` normalizes `publish_date` to calendar midnight and enforces `publish_date < filing_date` within 30 days. Independent cross-check across all **227** pairs in `track2_counterfactual_pairs.csv` found **`0` timestamp cutoff violations**.
- **SEC XBRL `filed_date < cutoff_date`:** `data_utils.py:95-96,120` strictly enforces `filed_date < filing_date` (avoiding intraday ambiguity because `companyfacts.zip` stores date-only `filed` strings). Independent recomputation on all `AAPL`, `NVDA`, and `TSLA` events yielded **`0` mismatches**; minimum observed `pit_days_since_filing` is **`24.0` days** (max `344.0`, `54` missing).
- **Trailing volatility & BigMover label:** `hist_4q_abs_move` (`42` initial NaNs = 1 per firm) and `hist_4q_abs_std` (`84` NaNs = first 2 per firm) update *after* recording prior stats (`02_build_track2...py:245-248`). BigMover cutoff (`imm_big_mover`) is train-only median **`0.026612`** (`2.66%`; `02_build_track2...py:331-333`). *(Note: `app.py` / `live_inference.py` UI labels currently display `"|ret| >= 3%"` instead of `"> 2.66% (train median)"` — minor label fix flagged for Task 6.)*
- **Scalers & selective thresholds:** `train_only_impute_and_scale()` fits medians/means/stds exclusively on `tr_mask` (`03_train_and_evaluate...py:231-266`), and validation selective quantiles freeze thresholds on validation splits strictly before test evaluation (`selective_curve_validation_calibrated()`).
