# MANUSCRIPT REVIEW — Line-by-Line Audit of `final_research/paper/manuscript.tex`

**Review Date:** 2026-12-06  
**Target Source:** `final_research/paper/manuscript.tex` (`300` lines; **note:** compiled PDF is maintained externally via Overleaf per explicit user policy keeping `.pdf` files out of the repository; the final 7-page recompiled Overleaf PDF was visually inspected and verified cleanly).

---

## 1. Checklist Against All 14 Required Scientific Corrections (Master Prompt Sec. 10)

| # | Required Scientific Check | Status Before Final Pass | Finding / Action Taken in Task 6 |
|---|---|---|---|
| 1 | Does not call SEC-derived proxies analyst consensus | **PASS** | Clearly quarantined Kaggle `eps_est`/`actual_eps` & labeled `EPS_{q-4}` as trailing SRW proxy (`cons_avail = 0`). |
| 2 | Clear distinction between actual reported EPS & proxies | **PASS** | Sec 5 explicitly separates verified PIT, derived XBRL proxies, and unavailable consensus. |
| 3 | Prediction cutoff explicitly defined | **PASS** | Defines $t_{\text{pre}}$ vs. $t_{\text{post}}$, `filed_date < filing_date`, `publish_date < filing_date`. |
| 4 | No future data used in pre-announcement prediction | **PASS** | Masked `x_rep=0`, `a_rep=0`, `is_post_session=0`, `seq_pre` `r=-0.062`. |
| 5 | BigMover results not described as directional accuracy | **PASS** | Explicitly labeled `Immediate_BigMover_Volatility` / earnings magnitude. |
| **6** | **Concatenation AUC (`0.7055`) NOT attributed to full gated model** | **FAIL -> FIXED & VERIFIED** | Fixed Abstract, Sec 3, Sec 7, and Conclusion to attribute **`6_FinBERT_LSTM_EARN_Concat` = `0.7055` (`0.7133` ens)** separately from **full gated `8_Full_No_CF_Consistency` = `0.6865` (`0.6961` ens, `ECE 0.0451`)** & **`9_Full_With_CF` = `0.6830` (`0.6906` ens)**. |
| 7 | Actual selective coverage reported, not just requested | **PASS** | Table 3 reports `Req / Actual Cov` (`32.8%`, `14.9%`); Sec 7 reports `20.35%` actual coverage. |
| **8** | **All sample sizes & company counts accurate** | **PARTIAL -> FIXED & VERIFIED** | Corrected Abstract & Table 1 to **`42 (46 CIK)`** firms for `1,773` events, Sec 4 to **`96` DIRECT** headlines in `227` events, credited Chen et al. (`[5]`) for Track 1's 12-stock corpus, and added the `1,753 / 1,773` (`98.87%`) SEC Exhibit 99.1 PEAD test in Sec 8. |
| **9** | **Statistical tests described accurately** | **PARTIAL -> FIXED & VERIFIED** | Clarified `p < 0.001` is bootstrap vs. `0.50` chance; stated explicitly that paired BigMover `ΔAUC` tests vs. baselines are **`p >= 0.55`**, `p = 0.035` vs. `No_Expectation` is **unadjusted** across 20 paired tests, and BigMover cutoff is `2.66%` train median. |
| 10 | All tables match saved CSVs | **PASS** | All rows of Table 1 (`42 (46 CIK)`), Table 2 (`earn_fusion_summary_comparison.csv`), Table 3 (`scaled_and_selective_accuracy_CLEAN_1TO1.csv`), and Table 4 (`earn_fusion_counterfactual_consistency.csv`) verified. |
| 11 | All figures match saved results | **PASS** | `fig_earn_ablation_comparison.png` and `fig_calibration_and_cf_consistency.png` verified against CSVs. |
| **12** | **Limitations & prior-work transparency** | **PARTIAL -> FIXED & VERIFIED** | Sec 8 reports `Bull vs. Bear` sentiment flattening (`0.1409 -> 0.0159` Immediate; `0.0456 -> 0.0100` PEAD); Sec 9 includes **`Prior Work Disclosure`** for Track 1 companion experiments `01–45`. |
| **13** | **Novelty & baseline accuracy descriptions** | **PASS -> FIXED & VERIFIED** | Corrected `StockNet` (`[21]` variational VAE, not "gated GRU") and moved `Loughran & McDonald` (`[13]`) strictly to Sec 2 financial-text lexicon; added **Noseda et al. (ETH Zürich, May 2026, arXiv:2605.25894)** and **CAMEF (KDD 2025, arXiv:2502.04592)**. |
| 14 | References real and verifiable | **PASS** | All **23 bibliography keys** verified & cited (`araci2019finbert`–`zhang2025camef`, incl. Kaggle `[2, 11]`, SEC EDGAR `[18]`, `flan-t5-base` `[6]`, `all-MiniLM-L6-v2` `[19]`, `DistilBERT` `[16]`, ETH Zürich `[14]`, CAMEF `[23]`); `MISSING BIB: set()`, `UNCITED BIB: set()`. |
