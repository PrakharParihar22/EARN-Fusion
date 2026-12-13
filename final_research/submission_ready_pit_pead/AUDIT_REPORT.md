# EARN-Fusion PIT PEAD Leakage Correction & Audit Report

**Audit Date:** 2026-12-13  
**Original Bundles Preserved Untouched:** `final_research/paper/`, `final_research/submission_ready/`, `final_research/{results,models,figures,tables}/`, Track 1 Experiments `01–45`, Track 2 `step01–step30`  
**Corrected Output Bundle:** `final_research/submission_ready_pit_pead/` (`manuscript.tex` + `figures/*.png` + `AUDIT_REPORT.md`), backed by `final_research/{results_pit_pead,models_pit_pead,figures_pit_pead,tables_pit_pead}/`

---

## 1. Summary of PIT PEAD Leakage Correction
1. Updated `final_research/src/data_utils.py` (`load_sec_acceptance_lookup`, `extract_xbrl_for_symbols`) and `final_research/experiments/02_build_track2_counterfactuals_and_dataset.py` to match every quarterly (`65–115` day) SEC US-GAAP XBRL fact in `companyfacts.zip` by `(CIK, accessionNumber)` to `acceptanceDateTime` in `submissions.zip` (converted UTC -> `America/New_York`).
2. Enforced `acceptanceDateTime_ET < react_close_date 16:00:00 ET` cleanly on `post_xbrl_eps`:
   - Preserved all **`1,773`** 1-to-1 Item 2.02 events (`1,383` train, `159` validation, `231` test), `X_mkt_seq`, `X_mkt_seq_post`, `imm_return`, `imm_big_mover`, `pead_5d_direction`, and `227` pre-filing counterfactual pairs.
   - Retained **`303`** legitimately pre-cutoff XBRL observations (`207` train, `36` validation, `60` test, including `76` prior-evening SEC Reg S-T filings).
   - Masked all **`93`** post-`16:00:00 ET` XBRL values (`62` train, `17` validation, `14` test) to `NaN` with `post_xbrl_avail = 0.0` (`0` timestamp-uncertain events).
3. Implemented `final_research/experiments/07_retrain_pit_pead.py` to recompute train-split-only standardization/imputation (`tr_all`) and retrain **only** affected PEAD configurations (`5`, `6`, `8`, `9`) + Exhibit 99.1 (`6`, `8`) across seeds `42–46`.
4. Verified `live_inference.py` (`EARNFusionEngine`) defaults to `results_pit_pead/` + `models_pit_pead/` so no post-cutoff XBRL feature reaches inference.

---

## 2. Before-vs.-After Verified Results (`PEAD_5d_Direction`, `n_test = 231`, 5-Seed Means)

| Model Configuration | Before Acc / AUC / ECE (`p` vs `0.5`) | After PIT-Clean Acc / AUC / ECE (`p` vs `0.5`) | Notes |
|---|---:|---:|---|
| `1_Market_Only_Classical` | `54.11% / 0.556 / 0.056 (0.1440)` | `54.11% / 0.556 / 0.056 (0.1440)` | Verified identical |
| `2_FinBERT_Only` | `52.73% / 0.495 / 0.152 (0.7895)` | `52.73% / 0.495 / 0.152 (0.7895)` | Verified identical |
| `3_Market_LSTM` | `55.32% / 0.543 / 0.056 (0.1240)` | `55.32% / 0.543 / 0.056 (0.1240)` | Verified identical |
| `4_FinBERT_Plus_LSTM` | `52.38% / 0.516 / 0.125 (0.9500)` | `52.38% / 0.516 / 0.125 (0.9500)` | Verified identical |
| `5_EARN_Only` | `52.47% / 0.509 / 0.064 (0.6775)` | **`51.43% / 0.510 / 0.070 (0.6605)`** | Retrained (5 seeds) |
| `6_FinBERT_LSTM_EARN_Concat` | `54.20% / 0.517 / 0.104 (0.6955)` | **`54.11% / 0.518 / 0.076 (0.8255)`** | Retrained (5 seeds) |
| `7_Full_No_Expectation` | `53.16% / 0.520 / 0.103 (0.9885)` | `53.16% / 0.520 / 0.103 (0.9885)` | Verified identical |
| `8_Full_No_CF_Consistency` | `50.48% / 0.518 / 0.159 (0.4405)` | **`51.43% / 0.536 / 0.094 (0.7090)`** | Retrained (5 seeds) |
| `9_Full_With_CF_Consistency` | `52.29% / 0.525 / 0.058 (0.4140)` | **`52.64% / 0.530 / 0.051 (0.3035)`** | Retrained (5 seeds) |

### Downstream PIT-Clean Changes
- **Counterfactual Consistency (`PEAD_5d_Direction`, `n = 73` covered test events):**
  - Paraphrase `|Δp|`: `0.0476 -> 0.0030` (**`15.7×`** reduction, flip rate `12.60% -> 3.29%`, vs. prior `29.2×` on `0.0908 -> 0.0031`).
  - Calibration ECE (`PEAD`): `0.0943 -> 0.0509` (vs. prior `0.1588 -> 0.0580`).
- **Exhibit 99.1 PEAD Ablation (`98.87%` press-release coverage):**
  - `6_FinBERT_LSTM_EARN_Concat`: `ex991_acc = 52.21%`, `ex991_auc = 0.5233` (`p = 0.4785`), `ece = 0.0940`.
  - `8_Full_No_CF_Consistency`: `ex991_acc = 50.82%`, `ex991_auc = 0.5145` (`p = 0.9150`), `ece = 0.0769`.
  - Unaffected baselines `2` (`0.4815` AUC) and `4` (`0.4843` AUC) reproduced identically.

---

## 3. Verification & Submission Recommendation
- **Status:** **`READY WITH LIMITATIONS`** (PIT XBRL look-ahead leakage in `PEAD_5d_Direction` is now **completely resolved and verified**; remaining scope limitations are structural data constraints—no historical IBES/FactSet consensus, sparse pre-filing news coverage `227/1,773`, pre-announcement calendar-day XBRL conservatism `filed_date < filing_date`, non-significant paired AUC contrasts on `n_test = 231`, and external Overleaf compilation required because no local TeX binary is installed).
