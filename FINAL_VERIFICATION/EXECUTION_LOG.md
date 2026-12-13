# EXECUTION LOG — Independent Audit & Release Verification

**Date:** 2026-12-06  
**Workspace:** `C:\Users\Prakhar Parihar\OneDrive\Desktop\Stock Market (Data Clinic)\EARN_Fusion_Research\`

---

## 1. Files Inspected
- **Repo Root:** `README.md`, `app.py`, `show_supervisor_results.py`, `.gitignore`, `requirements.txt`, `requirements-research.txt`, `PROJECT_COMPLETION_AUDIT.md`, `PAPER_EVIDENCE_AUDIT.md`
- **Track 2 (`EARN_FinData_Starter/`):** `README.md`, `step30_validation_calibrated_v2.py`, `outputs/step30/{scaled_universe_summary_V2.csv, scaled_and_selective_accuracy_CLEAN_1TO1.csv, scaled_ticker_cik_map.csv, step30_duplicate_summary.csv, step30_event_matching_duplicates_audit.csv, step30_pead_boundary_audit.csv}`, `outputs/step26/sec_verified_earnings_audit.csv`
- **Final Research (`final_research/`):** `README.md`, `REPRODUCIBILITY.md`, `FINAL_RESEARCH_AUDIT.md`, `requirements.txt`, `src/{data_utils.py, earn_fusion.py, metrics.py, live_inference.py}`, `experiments/{02_build_track2_counterfactuals_and_dataset.py, 03_train_and_evaluate_earn_fusion.py}`, `results/{earn_fusion_events_table.csv, earn_fusion_dataset.npz, track2_counterfactual_pairs.csv, earn_fusion_per_seed_results.csv, earn_fusion_summary_comparison.csv, earn_fusion_paired_tests.csv, earn_fusion_counterfactual_consistency.csv, earn_fusion_gate_weights.csv, earn_fusion_selective_curves.csv, earn_fusion_bigmover_test_predictions.csv, data_quality_audit_summary.json, dq_*.csv, expectation_variable_classification.csv}`, `models/*_seed42.pt` (`8` checkpoints), `tests/{test_earn_fusion_and_leakage.py, test_qa_integrity.py}`, `paper/manuscript.tex`

## 2. Key Commands Executed & Observed Outcomes
1. Workspace directory & size inventory script -> Verified `66` files (`11.20 MB`) in `final_research/`, `148` files (`5,072.90 MB`) in `EARN_FinData_Starter/`, `9,784` files (`200.38 MB`, excl. `research_env/`) in `Financial-News-Semantic-Audit/`.
2. Independent SEC/PEAD/Sequence/News/XBRL audit script -> Confirmed `14,372` (`364` firms) Step 30 V2 events (`34` dups resolved, `0` ties, `0` PEAD crossings), `1,773` (`42` unique symbols, `1,383 / 159 / 231`) `EARN-Fusion` events, `0` `Inf` values, `0` news cutoff violations, `0` XBRL recompute mismatches (`AAPL`/`NVDA`/`TSLA`), `corr(seq_pre[-1,0], imm_return) = -0.06243`, `corr(seq_pre[-1,0], return_1d) = 1.0`, `corr(seq_post[-1,0], imm_return) = 1.0`, `has_all_news_30d = 227`, `rep_is_direct = 96` (`31` test), BigMover train-median cutoff = `0.026612` (`2.66%`).
3. Independent metric & checkpoint verification (`scratch/verify_metrics_and_ckpts.py`) -> `0` per-seed vs summary mismatches; exact match on recalculated ensemble AUCs (`0.693358`, `0.688604`, `0.690642`), bootstrap CIs, paired tests; all `8` seed-42 `.pt` checkpoints matched `per_seed_results.csv` to `0.00e+00`–`1.11e-16` AUC.
4. Counterfactual & excessive-invariance probe (`scratch/verify_counterfactuals.py`) -> Verified `10.76×` (`Immediate_Direction`) & `29.18×` (`PEAD_5d_Direction`) paraphrase `|Δp|` drops, plus documented `EntitySwap` (`18.56×` / `35.27×`) and `Bull vs Bear` sentiment-polarity compression (`0.1409 -> 0.0159` Immediate; `0.0456 -> 0.0100` PEAD).
5. Syntax (`14` Python files), determinism (`diff = 0.0`), credential hygiene (`credential_named_files: []`), LaTeX integrity (`missing_refs: set()`, `single_backticks_in_tex: 0`), `unittest` (**11/11 OK**), `show_supervisor_results.py` -> All passed cleanly.

## 3. Bugs Discovered & Files Modified (Preserving Historical Experiments)
- **Bug 1 (`46` vs `42` companies & `111` vs `96` DIRECT headlines):** Corrected `final_research/paper/manuscript.tex`, `README.md`, and `app.py`.
- **Bug 2 (`0.7055` Concat vs `0.6865`/`0.6961` Gated Model Attribution & Unadjusted `p`):** Corrected Abstract, Sec 3, Sec 7, Sec 8, and Conclusion in `final_research/paper/manuscript.tex`, plus `app.py` and `show_supervisor_results.py`.
- **Bug 3 (`Bull vs Bear` excessive invariance nuance):** Added verified polarity probe observation to `final_research/paper/manuscript.tex` (Sec 8) & `app.py`.
- **Bug 4 (`BigMover` cutoff UI label `>= 3%` vs `> 2.66%`):** Fixed in `final_research/src/live_inference.py` and `app.py`.
- **Bug 5 (Stale script filenames in `final_research/REPRODUCIBILITY.md`):** Fixed `step30_validation_calibrated_v2.py` and `01_verify_data_and_quality.py`.
- **Full Documentation Sync Sweep:** Updated `final_research/LIMITATIONS.md`, `final_research/FINAL_RESEARCH_AUDIT.md`, `final_research/README.md`, `README.md`, `EARN_FinData_Starter/README.md`, `Financial-News-Semantic-Audit/README.md`, and added top baseline-snapshot banners to `PAPER_EVIDENCE_AUDIT.md` (alongside `PROJECT_COMPLETION_AUDIT.md`).
- **Bottleneck 2 SEC EDGAR Exhibit 99.1 Experiment:** Added `final_research/experiments/05_fetch_sec_exhibit991.py` & `06_eval_ex991_pead.py`, retrieving `1,753 / 1,773` (`98.87%`) official SEC Form 8-K press releases (`sec_ex991_texts.csv`, `sec_ex991_finbert_cache.npz`, `sec_ex991_pead_ablation.csv`); `PEAD_5d_Direction` ECE halved (`0.1588 -> 0.0759`) while AUC stayed `0.4815–0.5163` (`p >= 0.62`), empirically separating text sparsity from missing institutional consensus.
- **Pre-Submission Manuscript Fixes (`manuscript.tex`):** Credited Chen et al. (`[chen2024deep]`) as Track 1 12-stock source, corrected StockNet (`[xu2018stocknet]` variational VAE) and Loughran-McDonald (`[loughran2011liability]` lexicon ambiguity), added explicit citations for Kaggle (`[austinkaggle,kagglenews]`), SEC EDGAR (`[secedgar]`), `google/flan-t5-base` (`[chung2024scaling]`), `all-MiniLM-L6-v2` (`[wang2020minilm]`), `DistilBERT` (`[sanh2019distilbert]`), ETH Zürich May 2026 (`Noseda et al., arXiv:2605.25894`), and `CAMEF` (`Zhang et al., KDD 2025 / arXiv:2502.04592`), plus explicit Prior Work Disclosure.
- **Experiments Rerun?** None of the Track 1 (`01`–`45`, incl. `32` & `33`), Step 30 V2, or 5-seed `EARN-Fusion` training runs had code/data leakage bugs requiring retraining; existing outputs matched independent recalculation identically.
- **Created Deliverables (`FINAL_VERIFICATION/`):** All 16 verification reports (`WORKSPACE_INVENTORY.md` through `EXECUTION_LOG.md`).

## 4. Remaining External / Unresolved Items
1. Proprietary PIT I/B/E/S or FactSet analyst consensus history unavailable locally.
2. External Overleaf recompilation of `final_research/paper/manuscript.tex` required to refresh the user's externally kept PDF with the attribution/count edits made in Step 6 (PDFs excluded from workspace per user policy).
