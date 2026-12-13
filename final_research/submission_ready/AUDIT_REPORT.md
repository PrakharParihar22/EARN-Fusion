# EARN-Fusion Final Manuscript Audit & Submission-Readiness Report

**Audit Date:** 2026-12-13  
**Reviewed Manuscript / PDF:** `final_research/paper/manuscript.tex` (corresponding to uploaded 7-page IEEE PDF `Earn_fusion-1(2).pdf`)  
**Submission-Ready Output Directory:** `final_research/submission_ready/` (`manuscript.tex` + `figures/*.png` + `AUDIT_REPORT.md`; original `final_research/paper/manuscript.tex`, Track 1 Experiments `01–45`, and Track 2 datasets/checkpoints/CSVs preserved untouched)

---

## 1. Files Inspected
- **Manuscript & Verification Ledgers:** `final_research/paper/manuscript.tex`, `FINAL_PDF_RELEASE_CHECK.md`, `FINAL_VERIFICATION/FINAL_SUPERVISOR_REPORT.md`, uploaded 7-page IEEE PDF (`Earn_fusion`).
- **Track 1 Audit Scripts & Outputs:** `Financial-News-Semantic-Audit/experiments/22_rolling_temporal_backtest.py`, `Financial-News-Semantic-Audit/results/{rolling_temporal_backtest.csv, published_architectures_comparison.csv}`.
- **Track 2 Dataset, Model, Evaluation & Statistical Code:** `final_research/experiments/02_build_track2_counterfactuals_and_dataset.py` (`line 240`), `final_research/experiments/03_train_and_evaluate_earn_fusion.py` (`lines 170–490`), `final_research/src/metrics.py` (`lines 1–209`), `final_research/tests/{test_qa_integrity.py, test_earn_fusion_and_leakage.py}`.
- **Saved Experimental Result CSVs & Figures:** `final_research/results/{earn_fusion_summary_comparison.csv, earn_fusion_selective_curves.csv, earn_fusion_paired_tests.csv, earn_fusion_counterfactual_consistency.csv, sec_ex991_pead_ablation.csv}`, `EARN_FinData_Starter/outputs/step28/earn_published_architectures_comparison.csv`, `EARN_FinData_Starter/outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv`, `final_research/figures/*.png` (`4` PNG figures inspected visually in PDF and by pixel resolution).

---

## 2. Issues Found
1. **Abstract Accuracy Range & Missing Horizon Consistency (Task 4 & Task 6):**
   - Prior Abstract reported `"52.7%--56.8% accuracy and 0.496--0.558 ROC-AUC"` for immediate direction, omitting `2_FinBERT_Only` (`42.16%` Acc / `0.459` AUC), `5_EARN_Only` (`51.08%` Acc), `8_Full_No_CF_Consistency` (`52.55%` Acc), and `1_Market_Only_Classical` (`0.559` AUC) in `earn_fusion_summary_comparison.csv`, while Conclusion summarized `"~52%--57%"`.
   - `Immediate_Excess_Direction` (4th horizon, `9` configurations) was omitted from Table II and referenced only via a single paired test in Discussion.
2. **PEAD Table Label Framing (Task 2):**
   - Table II labeled `PEAD_5d_Direction` only as `(Purged)` — which refers to zero split-window crossings (`pead_split_safe`) — even though `02_build_track2_counterfactuals_and_dataset.py` (`line 240`) filtered XBRL `filed_date <= post_row["date"]`, admitting **`93` same-day filings accepted `>= 16:00 ET`** (`62` train, `17` validation, `14` test) alongside `303` `< 16:00 ET` filings (`396` total populated rows). Calling PEAD unconditionally clean in Table II risked overstating XBRL purity.
3. **Selective Prediction Ensemble & Coverage Explanation (Task 3):**
   - Text did not spell out explicitly that selective evaluation in `metrics.py` (`lines 181–208`) and `03` (`lines 451–453`) uses **5-seed ensemble confidence** (`|ens_prob - 0.5|`) rather than a single seed, why freezing the `85th` 2019 validation percentile (`0.1792`) yields **`47 / 231 = 20.35%`** realized test coverage instead of exact `15%`, and that both `82.98%` (`39/47`) accuracy and `0.830` ROC-AUC are evaluated on those same `47` observations.
4. **Track 1 Rolling Fold Details & Statistical Methodology Clarity (Task 6 & Task 7):**
   - Section VII omitted the exact Track 1 5-fold expanding structure (`50%` initial date block, `5` test blocks from `2021-11-09` to `2022-09-20` with `n=447–472`, inner `15%` validation tail, normalized `headline_clean` purging).
   - It also needed to distinguish explicitly that Table II point metrics are **5-seed means** (`seeds 42–46`, `1` deterministic classical baseline) while bootstrap CIs and `p`-values (`2,000` **event-level** resamples) are computed on **5-seed ensemble predictions**, and that `p = 0.0350` (`Immediate_Excess_Direction` vs. zeroed-expectation `7_Full_No_Expectation`) is unadjusted across `20` paired tests (`p >= 0.5455` on BigMover).
5. **Contextual vs. Controlled Baselines in Table III (Task 5):**
   - Needed explicit statement in Table III caption and Section VII prose that published benchmarks (`Noseda 2026`, `HAN 2018`, `Chen 2024`, `StockNet 2018`, `MAN-SF 2020`, `CAMEF 2025`) span different tasks, periods, class setups, and inputs and are **contextual references only**, unlike the controlled local 5-seed column.

---

## 3. Corrections Made (in `final_research/submission_ready/`)
- **Task 4:** Updated Abstract and Section IX Conclusion to state **`42.16%--56.80%` accuracy and `0.459--0.559` ROC-AUC across all nine configurations (`52.55%--56.80%` excluding standalone text/EARN encoders)** — verified against all rows in `earn_fusion_summary_comparison.csv`.
- **Task 2:** Relabeled PEAD in Table II as `PEAD_5d_Dir (Cal-Day*)`, added explicit Table II caption qualification regarding the `93` same-day post-16:00 ET XBRL filings (`62/17/14`) and zeroed `x_rep` on baselines `1–4` and `7`, and stated the trade-off in the Abstract.
- **Task 3:** Documented exact validation-quantile mechanics (`85th` percentile of `|ens_val - 0.5|` = `0.1792`, yielding `n = 47 / 231 = 20.35%` realized test coverage on `8_Full_No_CF_Consistency`, `82.98%` = `39/47` Acc and `0.830` AUC on the exact same subset, contrasted explicitly against `62.94%` full-test accuracy).
- **Task 5:** Updated Table III caption and Section VII prose to separate contextual published metrics from controlled same-dataset 5-seed reproductions.
- **Task 6:** Documented exact Track 1 5-fold chronological splitting (`22_rolling_temporal_backtest.py`) in Section VII and added all **`9` rows of `Immediate_Excess_Direction`** directly into **Table II** (`36/36` rows verified cell-by-cell against `earn_fusion_summary_comparison.csv`).
- **Task 7:** Documented 5-seed means vs. 5-seed ensemble event-level bootstrap (`2,000` draws), exact BigMover paired `p`-values (`>= 0.5455`), and explicit multiple-comparison qualification for `p = 0.0350` (`Immediate_Excess_Direction` vs. `7_Full_No_Expectation`, tied with `3_Market_LSTM` at `p = 0.9315`).
- **Task 10 Setup:** Placed the standalone LaTeX + PNG bundle cleanly in `final_research/submission_ready/` without altering `final_research/paper/manuscript.tex` or any saved dataset/checkpoint/CSV.

---

## 4. Corrections NOT Made and Why
- **PEAD Retraining (`93` Same-Day Post-Close XBRL Filings):** Did **not** modify `02_build_track2_counterfactuals_and_dataset.py` or retrain PEAD models (`5`, `6`, `8`, `9`), per Rule 3 & Task 2 (`"Do not retrain automatically. Report the expected changes and ask for approval first"`).
  - *Expected Impact if Approved & Executed:* `submissions.zip` contains valid `acceptanceDateTime` timestamps for all events. Enforcing strict `filed_date < filing_date` (or `< 16:00 ET` at `post_row["date"]`) drops populated `post_xbrl_eps` rows from `396 -> 303` (`-62` train, `-17` val, `-14` test). Because purged `PEAD_5d_Direction` AUC is already `0.509–0.525` (`p >= 0.4140`) and Exhibit 99.1 PEAD stayed `0.4815–0.5163`, removing those `93` rows would only make PEAD strictly intraday-verified without improving PEAD accuracy.
- **Local PDF Compilation (`Task 10 Step 2`):** Not executed locally because no TeX compiler (`pdflatex`, `xelatex`, `lualatex`, `tectonic`) is installed on the Windows host (must be compiled via Overleaf).

---

## 5. Experimental Claims Independently Verified
- `earn_fusion_summary_comparison.csv`: **36/36 rows** (`4` horizons × `9` models) verified cell-by-cell (`Acc`, `F1`, `ROC-AUC`, `ECE`, `Brier`, `p_vs_0_5`) against Table II in `submission_ready/manuscript.tex` (`0` mismatches).
- `earn_fusion_selective_curves.csv`: Row 45 verifies `8_Full_No_CF_Consistency` (`requested=0.15`, `thresh=0.179229`, `actual_cov=0.203463`, `n=47`, `acc=0.829787`, `roc_auc=0.830317`, `TN=7, FP=6, FN=2, TP=32`).
- `earn_fusion_paired_tests.csv`: All `20` paired tests verified (`BigMover` `p >= 0.5455`; only `Immediate_Excess_Direction` vs. `7_Full_No_Expectation` shows raw `p = 0.0350`).
- `rolling_temporal_backtest.csv`: All `5` folds verified (`2021-11-09` to `2022-09-20`, `n = 472, 462, 448, 447, 458`).
- QA Suite (`final_research/tests`): **`11/11` tests passed** in `0.217s`.

---

## 6. Remaining Limitations
1. No proprietary point-in-time I/B/E/S or FactSet analyst consensus (`cons_avail = 0`); SEC XBRL expectation features are trailing proxies.
2. Preserved `PEAD_5d_Direction` runs retain `93` same-day `>= 16:00 ET` 10-Q/10-K XBRL rows until retraining is approved.
3. Directional accuracy stays near random walk (`42.16%–56.80%`, `p >= 0.11`), and paired BigMover AUC differences over `Market_LSTM` / `FinBERT+LSTM` are statistically non-significant (`p >= 0.5455`).
4. `+CF` regularization suppresses `EntitySwap` (`0.0020`) and polarity sensitivity (`0.1409 -> 0.0159` ImmDir) alongside paraphrases.
5. Pre-filing historical news is sparse (`227` covered / `96` event-level `DIRECT` flags across `1,773` Item 2.02 filings).

---

## 7. Compilation & PDF Validation Status
- **LaTeX Source Structural Check (`final_research/submission_ready/manuscript.tex`):** Passed cleanly (`MISSING BIB: set()`, `UNCITED BIB: set()`, `MISSING REFS: set()`, `ENV MISMATCH: False`, original `final_research/paper/manuscript.tex` preserved unchanged).
- **PDF Compilation:** **Blocked locally** (no local LaTeX binary available). Must upload `final_research/submission_ready/` (`manuscript.tex` + `figures/*.png`) to **Overleaf**, compile, and visually inspect the rendered PDF (especially confirming `Table II`'s expanded `36` rows stay balanced within IEEE page budget).

---

## 8. Whether Model Retraining Was Necessary
- **Optional (Not Executed Pending Approval):** Strictly speaking, pre-announcement targets (`Immediate_Direction`, `Immediate_Excess_Direction`, `Immediate_BigMover_Volatility`) and Step 30 V2 (`364` firms) are **already clean (`filed_date < filing_date`)** and require **zero retraining**. Only `PEAD_5d_Direction` (`EARN`-enabled models `5`, `6`, `8`, `9`) would need retraining if you want to remove the `93` same-day `>= 16:00 ET` XBRL rows rather than retaining them with explicit disclosure.

---

## 9. Final Submission Recommendation
**READY WITH LIMITATIONS** — Pending (1) Overleaf compilation and page-layout check of `final_research/submission_ready/manuscript.tex` (with its expanded 36-row Table II), and (2) your decision on whether to keep the explicitly disclosed `93` same-day PEAD XBRL rows or approve retraining `PEAD_5d_Direction` cleanly without them.
