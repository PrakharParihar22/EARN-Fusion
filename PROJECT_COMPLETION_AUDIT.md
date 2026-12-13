# PROJECT COMPLETION AUDIT — EARN-Fusion Research Workspace (Initial Baseline Snapshot)

> **Status Update:** This baseline snapshot reflects the workspace **prior** to running Step 30 V2 validation, building `final_research/`, training the 3-branch PyTorch `EARN-Fusion` suite, consolidating `app.py` / `show_supervisor_results.py`, and retiring legacy `Financial-News-Semantic-Audit/paper/` & `figures/`. See [FINAL_RESEARCH_AUDIT.md](final_research/FINAL_RESEARCH_AUDIT.md) for the completed final audit and verification report.

**Date:** 2026-12-04  
**Workspace Root:** `c:\Users\Prakhar Parihar\OneDrive\Desktop\Stock Market (Data Clinic)\EARN_Fusion_Research`  
**Audit Basis:** Direct read-only inspection of all workspace directories, Python scripts, model definitions, outputs (`CSV`/`NPZ`/`PT`), data archives, and LaTeX manuscript (`Financial-News-Semantic-Audit/paper/manuscript.tex`) prior to making new edits or running experiments.

---

## 1. Existing Project Components

| Component / Path | Role in Workspace | Status |
|---|---|---|
| `Financial-News-Semantic-Audit/` | **Track 1**: Daily financial-news stock prediction audit (`4,686` cleaned observations across 12 US equities, 2021–2022), leakage removal, rolling CV, published architecture comparisons (`Chen2024`, `StockNet`, `MAN-SF`, `HAN`), structural sensitivity (`n=2,287`), and counterfactual semantic/paraphrase robustness (`Exp 24–42`). | **Executed & Preserved** (`experiments/01`–`45` outputs present on disk). |
| `Financial-News-Semantic-Audit/src/models/` | PyTorch modules: `LSTMBaseline` (`lstm_baseline.py`) and `DeepFusionModel` (`deep_fusion.py` — 2-branch market LSTM + FinBERT text MLP concatenation, **no EARN branch**). | **Implemented (Track 1 2-branch only)**. |
| `Financial-News-Semantic-Audit/models/` | Saved checkpoints (`aapl_lstm_baseline.pt`, `deep_fusion_baseline.pt`) and `market_scalers/`. | **Present on disk**. |
| `Financial-News-Semantic-Audit/figures/` & `paper/` | Publication 300-DPI PNG figures (`fig1`–`fig5`) and `manuscript.tex` / `manuscript.md` (7-page ACM `sigconf` paper). | **Present (needs update after new EARN-Fusion + Step 30 validation results)**. |
| `EARN_FinData_Starter/` | **Track 2**: SEC EDGAR-verified earnings-announcement & historical news pipeline (`step01_verification` + `step02`–`step30`), plus `step30_validation_calibrated.py` and `stage1_legacy/`. | **Steps 01–30 executed; `step30_validation_calibrated.py` modified but NOT re-executed after Item 2.02 + PEAD/duplicate diagnostics**. |
| `app.py` & `show_supervisor_results.py` | Streamlit web demo (`app.py`) and CLI headline metric printer (`show_supervisor_results.py`). | **Complete for existing static results**. |
| `PAPER_EVIDENCE_AUDIT.md` | Line-by-line claim-to-disk verification report for the 7-page manuscript. | **Completed**. |

---

## 2. Complete Inventory of Existing Experiments

### 2.1 Track 1: `Financial-News-Semantic-Audit/experiments/` (Scripts `01`–`45`)
> **Preservation Notice:** All Track 1 experiments `01`–`45`—specifically **Experiments 32 (`32_clause_level_semantic_filter.py`) and 33 (`33_generate_matched_paraphrases.py`)**, as well as counterfactual scripts `24`–`42`—have already been executed and saved in `results/` and `semantic_audit/`. They are **preserved unmodified and will not be rerun unnecessarily**.

| Exp ID(s) | Research Question | Input Dataset | Data Split | Model / Config | Output File(s) | Key Verified Metrics | Execution | Verification |
|---|---|---|---|---|---|---|---|---|
| `01`–`10` | AAPL & 12-stock ingestion, LSTM/FinBERT baselines | Raw `headlinesIter*.csv`, prices | Chronological split (`train/val/test`) | `LSTMBaseline`, `Logistic`, `HistGB`, FinBERT embeddings | `aapl_*.csv`, `all_stocks_multimodal.csv` | AAPL LSTM `0.5054` acc / `0.4760` AUC | Executed | Historical baseline |
| `11`–`14` | Cross-split duplicate headline leakage check & removal | `all_stocks_with_split.csv` (`4,771` rows) | `3,322 / 676 / 688 = 4,686` | `85` cross-split duplicates removed (`1,118` dup rows) | `all_stocks_with_split_clean.csv`, clean `.npz` | `4,686` clean obs across 12 stocks | Executed | **Verified** |
| `15`, `16`, `17`, `21` | Cleaned 12-stock linear vs. unweighted DeepFusion baselines | Clean CSV + `.npz` | `3,322 / 676 / 688` (`seed=42`) | `LogisticRegression`, `HistGB`, `DeepFusionModel` | `linear_multimodal_fusion.csv`, `deep_fusion_overall_metrics.csv` | `Late_Fusion_Equal`: `53.20%` acc / `0.5383` AUC; unweighted DeepFusion collapsed (`48.4%`, recall `0.0056`) | Executed | **Verified** |
| `18`–`20` | News aggregation representations & target-definition leakage audit | Clean 12-stock + daily news | `3,322 / 676 / 688` | Rep Headline vs. All-News Mean/Weighted; TrueNextDay vs. PublicCodeTarget | `news_representation_comparison.csv`, `target_semantics_audit.csv` | RepHeadline `53.16%`; PublicCodeTarget leakage inflated Market to `97.38%` acc (`0.9977` AUC) | Executed | **Verified** |
| `22`–`23` | Expanding-window rolling CV & block bootstrap significance | `all_stocks_with_split_clean.csv` | 5 expanding folds (`n=2,287` OOF) | `C_VALUES` tuned on `inner_val=0.15`; date-cluster bootstrap (`5000` draws) | `rolling_temporal_backtest.csv`, `rolling_bootstrap_significance.csv` | `Text 0.5030 (p=0.845)`, `Market 0.5127 (p=0.472)`, `LateFusion_Equal 0.5164 (p=0.257)` | Executed | **Verified** |
| `24`–`27` | Structural sensitivity controls (shuffled, other-stock, shifted, zeroed news) | Clean 12-stock (`n=2,287`) | 5 expanding folds | Structural perturbation pairs vs. unperturbed predictions | `structural_sensitivity_summary.csv`, `structural_control_contrasts.csv` | Text flip rates `47.35%–51.33%` (`mean \|Δp\| 0.120–0.169`) | Executed | **Verified** |
| `28`–`31` | Controlled semantic perturbations (`EntitySwap`, target-relevance filter) | Rolling test headlines (`n=2,287`) | Same expanding folds | Rule/entity substitution & target-ticker relevance filtering | `controlled_semantic_perturbations_target_relevant.csv` | `671` EntitySwap candidates identified | Executed | **Verified** |
| **`32`** | **Clause-level target relevance filtering** (`32_clause_level_semantic_filter.py`) | Target-relevant perturbations | `n=2,287` corpus | Exact company alias & clause isolation | `controlled_semantic_perturbations_verified.csv` | Verified target-entity pairs prepared for paraphrasing | Executed | **Preserved (Do not rerun)** |
| **`33`** | **Matched meaning-preserving paraphrase generation** (`33_generate_matched_paraphrases.py`) | Verified perturbations | `671` rows -> `n=78` paired | `google/flan-t5-base` + `all-MiniLM-L6-v2` sim >= `0.86` | `matched_paraphrase_controls.csv` (`671`) | `78` paired entity/paraphrase controls produced | Executed | **Preserved (Do not rerun)** |
| `34`–`41` | Paraphrase verification, attribution, representation distance, caliper matching, logit alignment | `matched_paraphrase_controls.csv` | `n=78` paired (`21/31/51` calipers) | Date-cluster bootstrap (`SEED=42`, `N=5000`) | `distance_matched_semantic_results.csv`, `matched_semantic_attribution_summary.csv` | Caliper `<=0.02`: Entity `0.0375` vs. Para `0.0582` (`p=0.0168`); `<=0.05`: `0.0359` vs. `0.0656` (`p=0.0024`) | Executed | **Verified** |
| `42` | 5-seed balanced `DeepFusionModel` (`42–46`) & multi-backbone CV/counterfactuals | Clean 12-stock + 3 backbones | `688` test (5 seeds); `n=2,343` OOF; `n=78` pairs | `FinBERT`, `DistilBERT`, `MiniLM`; `n_boot=3000`, `seed=42` | `deep_fusion_multiseed_balanced.csv`, `multibackbone_rolling_backtest.csv`, `multibackbone_counterfactual_robustness.csv` | 5-seed DeepFusion `48.63%±0.96%` / AUC `0.4907`; FinBERT para `p=0.6027`, DistilBERT `p=0.7413`, MiniLM `p=0.0000` (`p<0.001`) | Executed | **Verified** |
| `43` | Publication figure generation (`fig1`–`fig5` @ 300 DPI) | Track 1 & Track 2 CSVs | Static aggregation | Matplotlib script (`43_generate_publication_figures.py`) | `figures/fig1..fig5.png` | All 5 PNGs generated (`fig5a` hardcoded counts) | Executed | Needs refresh after Track 2 updates |
| `44` | Published deep baselines (`Chen2024`, `StockNet`, `MAN-SF`, `HAN`) + leakage diagnostic | Clean 12-stock (`n=688`) | 5 seeds (`42–46`) | Reproduced PyTorch models; stdout leakage check | `published_architectures_comparison.csv` | `48.43%–52.47%` Acc (`Chen2024` leakage `69.68% -> 51.30%` stdout-only) | Executed | **Verified** (stdout gap noted) |
| `45` | Top-2-layer FinBERT end-to-end fine-tuning | Clean 12-stock (`n=688`) | `3,322 / 676 / 688`, `SEED=42` | Layers `10–11 + pooler`, `lr=2e-5`, 3 epochs | `finbert_top2_finetune_check.csv` | Best val AUC `0.4679`; Test Acc `50.73%` / AUC `0.4779` | Executed | **Verified** |

### 2.2 Track 2: `EARN_FinData_Starter/` (`step01`–`step30`)

| Step(s) | Scope & Description | Output File(s) | Status | Critical Findings / Issues |
|---|---|---|---|---|
| `step01` & `stage1_legacy` | External EPS pilot (`tesla_seven_event_evidence.csv`) and exploratory Stage-1 scripts | `outputs/stage1_legacy/*` (`140` preliminary rows) | Executed | Superseded exploratory pilot; preserved. |
| `step02`–`step13` | 40-stock price audit, `t+1->t+2` drift target, EPS numerical & consensus sensitivity (`1,333` events) | `outputs/step02..step13/*` | Executed | Revealed Kaggle `eps_est` discrepancy (`GS 3.45 vs 3.78`, `TSLA -0.686 vs -0.99 / -1.21`) and unverified PIT status. |
| `step14`–`step16` | 40-stock classical Logistic & 20-day LSTM market baselines | `market_baseline_metrics.csv`, `market_lstm_metrics.csv` | Executed | Test Acc `52.76%` / AUC `0.4859` (Logistic), `50.77%` / AUC `0.4314` (LSTM). |
| `step17`–`step21` | Cross-archive news audit (`1,465` rows, 7/40 companies -> expanded), 4-class relevance rule filter v2 | `outputs/step17..step21/*` | Executed | Rule v2: `89.80%` dev (`44/49`), `71.43%` holdout (`15/21`, `100%` DIRECT recall). |
| `step22`–`step23` | Expansion to 47 news-covered firms (`2,031` events: `1,578 / 186 / 267`, `5,823` matched news rows) & provenance audit | `news_aligned_earnings_events.csv`, `eps_timing_provenance_summary.csv` | Executed | `84.64%` (`226/267`) test events lacked Kaggle release times before SEC rescue; `27.77%` (`564/2,031`) EPS flagged. |
| `step24`–`step25` | Multi-backbone pre-event embeddings (`30d/7d`, `publish_date < entry_date`) & 5-seed `MarketLSTM`/`DeepFusionNet` + counterfactuals | `multibackbone_event_features.npz`, `multiseed_deep_fusion_results.csv`, `rolling_cv_bootstrap_results.csv`, `earn_news_counterfactual_controls.csv` | Executed | Rolling CV `n=399` AUCs `0.476–0.542` (`p>=0.15`); 5-seed DeepFusion `0.489–0.504` AUC. |
| `step26`–`step27` | Bulk SEC EDGAR mapping (`46/47` CIKs), Item 2.02 (`1,799`), `313` rescued times, GAAP EPS (`34.55%` match on `1,201` paired), immediate vs. drift benchmark (`n=235/237`) | `outputs/step26/*`, `outputs/step27/*` | Executed | Immediate `LateFusion` `55.32%` / AUC `0.555` (`p=0.162`) vs. Drift `0.484–0.496` AUC. |
| `step28` | 5-seed reproduction of `Chen2024`, `StockNet`, `MAN-SF`, `HAN` on EARN `direct_30d` (`n=267`) | `earn_published_architectures_comparison.csv` | Executed | `48.84%–52.73%` Acc (`0.5055–0.5258` AUC). |
| `step29` | News46 PIT XBRL fundamentals + train-only PCA(8) text across horizons (`n=231`) | `improved_signals_horizons_results.csv` | Executed | `Immediate_Excess HistGB` `58.44%` Acc; `Immediate_BigMover_Volatility Logistic` `65.37%` Acc / `0.6942` AUC. |
| `step30` (legacy) | Original `step30_scaled_and_selective_accuracy.py` | `scaled_and_selective_accuracy.csv` (**Preserve untouched; mark Superseded**) | Executed (`03-Dec`) | **(1)** Allowed `10-Q`/`10-K` filings; **(2)** Computed selective confidence quantile on **test probabilities**; **(3)** Reused all-firm validation distribution for `EvalNews46`. |
| **`step30_validation_calibrated.py`** | Corrected Step 30 script (edited cleanly for Item `2.02` only, `va_mask` alignment, val-calibrated thresholding, duplicate/PEAD diagnostics) | Existing `scaled_and_selective_accuracy_VALIDATION_CALIBRATED.csv` (`04-Dec 21:01`) is **STALE** relative to `21:11`/`21:15` edits; `step30_event_matching_duplicates_audit.csv` & `step30_pead_boundary_audit.csv` **do NOT exist yet**. | **Modified — Needs Execution & Audit Completion** | Must archive stale `21:01` CSV or save versioned output, run script, inspect duplicates & PEAD crossings, implement 1-to-1 ambiguity policy + PEAD-specific purge, and complete PIT audit (Sec 4.1–4.4). |

---

## 3. Existing Gaps & Unfinished Research Work

1. **Active Step 30 Validation Not Completed (Section 4):**
   - `step30_validation_calibrated.py` has not yet been executed with the `8-K`/`8-K/A` Item `2.02` filter and duplicate/PEAD diagnostics.
   - `step30_event_matching_duplicates_audit.csv` and `step30_pead_boundary_audit.csv` do not exist yet; ambiguity policy and PEAD-specific purge are not yet applied.
   - Point-in-time audit (date-only `filed_date < cutoff_date` vs. SEC `acceptanceDateTime`, `hist_4q_abs_move` ordering, `pit_net_margin` same-period matching, SUE quarter consistency) has not been programmatically verified and logged.
2. **Formal Data Quality & Expectation-Data Classification Reports Missing (Sections 5 & 6):**
   - Consolidated quality reports for `earnings_latest.csv`, `stock_prices_latest.csv`, `companyfacts.zip`, `submissions.zip`, and `historical_news/2017–2020_processed.json.xz` (including company-wise/year-wise/eligibility news coverage reports) are scattered across step stdout logs rather than unified, verifiable audit reports.
   - Expectation variables have not been formally classified into Verified PIT vs. Non-PIT Kaggle vs. Derived PIT Financial vs. Unavailable, nor separated cleanly into Pre-Announcement vs. Post-Announcement prediction timestamps.
3. **Complete 3-Branch `EARN-Fusion` Architecture & Full Experimental Suite Missing (Sections 7, 8, 9, 10):**
   - **Critical architectural gap:** No PyTorch `EARN-Fusion` neural network currently exists that unites **Branch A (FinBERT text)** + **Branch B (Market LSTM)** + **Branch C (EARN Expectation-Aware Reasoning Network)** + **Fusion Layer** with a documented mathematical formulation, counterfactual consistency objective/evaluation, checkpoints, config files, and all **9 required comparative regimes** (`Market-only`, `FinBERT-only`, `Market LSTM`, `FinBERT+LSTM`, `EARN-only`, `FinBERT+LSTM+EARN`, `Full w/o expectation`, `Full w/o counterfactual consistency`, `Full w/ counterfactual consistency`).
4. **Reproducibility Packaging, Automated Tests & Final Manuscript Revision Missing (Sections 11, 12, 13):**
   - No `final_research/` organization (`src/`, `configs/`, `tests/`, `tables/`, `figures/`, `logs/`, `REPRODUCIBILITY.md`, `DATA_PROVENANCE.md`, `LIMITATIONS.md`, `FINAL_RESEARCH_AUDIT.md`).
   - No automated `pytest`/`unittest` suite testing data invariants, split separation, zero-leakage guarantees, or tensor shapes.
   - `Financial-News-Semantic-Audit/paper/manuscript.tex` reflects the prior 7-page draft (pre-`8-K Item 2.02` validation-calibrated Step 30 fix, pre-3-branch `EARN` network evaluation, includes `p=0.0000` in places/CSVs, and lacks full 20-section completion structure + honest expectation-proxy framing). Also note `pdflatex`/`xelatex`/`tectonic` is **not installed** in the local environment (PDF compilation tool gap to record explicitly).

---

## 4. Data Availability Summary (Verified on Local Disk)

| Data Asset | Path | Size / Scale | Key Limitations |
|---|---|---|---|
| Kaggle Earnings | `EARN_FinData_Starter/data/earnings_latest.csv` | `8.88 MB` (`168,603` rows, `5,569` symbols) | Missing consensus timestamps & GAAP/Non-GAAP labels; `release_time` missing on many post-2019 rows. |
| Kaggle Stock Prices | `EARN_FinData_Starter/data/stock_prices_latest.csv` | `2.09 GB` | Split coefficients verified/corrected in Step 06/22/29/30; requires anomaly screening. |
| SEC Submissions | `EARN_FinData_Starter/data/submissions.zip` | `1.58 GB` | Bulk SEC EDGAR JSONs with exact UTC `acceptanceDateTime`, `form`, and `items` (e.g., `2.02`). |
| SEC CompanyFacts | `EARN_FinData_Starter/data/companyfacts.zip` | `1.43 GB` | Bulk XBRL `us-gaap` quarterly facts with `filed` date-only timestamps (no intraday time). |
| Historical News | `EARN_FinData_Starter/data/historical_news/2017..2020_processed.json.xz` | `5.74 MB` compressed (`4` yearly archives) | Sparse pre-2017/post-2020 coverage; only ~22% `DIRECT` company relevance across matches. |
| Precomputed Track 2 Tensors | `EARN_FinData_Starter/outputs/step24/multibackbone_event_features.npz` | `2,031` events × (`20×4` market seq, `FinBERT 768`, `DistilBERT 768`, `MiniLM 384`, sentiment `3`) | Covers the 47-stock News universe (`2012–2021`). |
| Verified Analyst Consensus History | *(External proprietary / IBES / FactSet)* | **Unavailable locally** (except `56`-event pilot / `4`-row `step13` sample) | **Hardware/Data Blocker for Historical Analyst Consensus**: Cannot train on true historical point-in-time IBES/FactSet consensus across `2,031` / `15,000+` events without proprietary vendor feeds; must use verified SEC XBRL PIT expectation proxies (Pre-announcement) & PIT reported surprise (Post-announcement when filed prior to cutoff). |

---

## 5. Hardware & Toolchain Constraints

- **Compute:** Python `torch 2.13.0+cpu` (`cuda: False`), `scikit-learn 1.9.0`, `transformers 5.13.1`. CPU-only training means precomputed FinBERT/DistilBERT/MiniLM embeddings (`.npz`) and vectorized `step24` / `step30` pipelines run in seconds-to-minutes, whereas re-running full end-to-end transformer fine-tuning over `15,000+` full articles on CPU is computationally prohibitive. Using cached FinBERT embeddings + PyTorch `LSTMBaseline` + `EARN` MLP/attention branches (hidden dims `32–64`, `5` seeds) runs cleanly in under a few minutes on CPU.
- **LaTeX Compiler:** Neither `pdflatex`, `xelatex`, `lualatex`, nor `tectonic` is installed on PATH (`Test-Path` MiKTeX = `False`). Updated LaTeX manuscript and compiled Python-generated high-DPI figures/tables will be fully produced, while PDF compilation will be documented explicitly as an environment-tool blocker unless a Python PDF or LaTeX binary is installed.

---

## 6. Recommended Dependency-Ordered Execution Plan

1. **Preserve & Version Baseline:** Keep all Track 1 (`01`–`45`, especially `32` & `33`) and legacy Track 2 (`step01`–`step30`) CSVs completely intact; archive the stale `21:01` `scaled_and_selective_accuracy_VALIDATION_CALIBRATED.csv` under `outputs/step30/archive_pre_item202/` before re-executing Step 30.
2. **Complete Section 4 (Step 30 Validation, Duplicate Audit, PEAD Purge & PIT Audit):**
   - Execute `step30_validation_calibrated.py`, inspect duplicate filing assignments (`step30_event_matching_duplicates_audit.csv`), implement defensible 1-to-1 / ambiguity-rejection policy, build `step30_pead_boundary_audit.csv`, apply PEAD-specific split-crossing purge (without touching immediate-reaction targets), verify SEC `acceptanceDateTime` preservation & PIT alignment (`pit_net_margin` same-period matching, `hist_4q_abs_move` causal ordering, SUE quarter consistency), and produce final clean `scaled_and_selective_accuracy_VALIDATION_CALIBRATED_V2.csv`.
3. **Complete Sections 5 & 6 (Data Quality & Expectation-Data Resolution):**
   - Run automated data quality audits across `earnings_latest.csv`, `stock_prices_latest.csv`, `submissions.zip`, `companyfacts.zip`, and `historical_news/2017–2020_processed.json.xz`.
   - Formally classify expectation features into Pre-Announcement PIT proxies (seasonal random walk EPS expectation / trailing PIT volatility / SUE / margin trend) vs. Post-Announcement SEC-reported surprise, and document all proxy boundaries in `DATA_PROVENANCE.md` and `LIMITATIONS.md`.
4. **Implement & Evaluate Sections 7–10 (3-Branch `EARN-Fusion` Architecture & Ablations):**
   - Build clean modular implementation inside `final_research/src/` (`FinBERT` Branch A + `LSTM` Branch B + `EARN` Branch C + Fusion layer + Counterfactual Consistency regularization/evaluation).
   - Run 5-seed multi-horizon evaluations (Pre-Announcement `Immediate_Direction`, `Immediate_Excess_Direction`, `Immediate_BigMover_Volatility`, purged `PEAD_5d_Direction`, plus Post-Announcement PIT-verified reaction where valid) across all **9 required model comparisons**, calibration metrics (ECE/Brier), selective confidence curves, counterfactual consistency metrics, bootstrap CIs (`p < 0.001` instead of `p = 0.0000`), and error analysis.
5. **Organize `final_research/`, Write Tests, Update Paper & Audit (Sections 11–15):**
   - Assemble `final_research/` (`src/`, `configs/`, `data_documentation/`, `experiments/`, `models/`, `results/`, `figures/`, `tables/`, `paper/`, `logs/`, `tests/`, docs), run `py_compile`, unit tests, data-validation tests, and independent metric recalculations, update LaTeX manuscript to full academic structure grounded strictly in verified CSVs, and deliver `FINAL_RESEARCH_AUDIT.md` + completion matrix.
