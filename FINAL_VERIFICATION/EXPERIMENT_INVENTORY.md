# EXPERIMENT INVENTORY — Track 1, Track 2, and Final EARN-Fusion

**Inspection Date:** 2026-12-06  

---

## 1. Track 1 — `Financial-News-Semantic-Audit/` (`45` scripts preserved untouched)

| Scope | Scripts | Key Preserved Outputs | Notes |
|---|---|---|---|
| Data ingestion, duplicate headline purge & baselines | `01`–`23` | `results/linear_multimodal_fusion.csv`, `rolling_temporal_backtest.csv`, `rolling_bootstrap_significance.csv`, `target_semantics_audit.csv` | Purged `85` cross-split duplicate rows (`4,771` → `4,686`); audited `PublicCodeTarget` leakage. |
| Structural sensitivity & counterfactual perturbations | `24`–`31`, **`32`**, **`33`**, `34`–`41` | `semantic_audit/structural_control_contrasts.csv`, `controlled_semantic_perturbations_verified.csv`, `matched_paraphrase_controls.csv`, `distance_matched_semantic_results.csv` | **Exps 32 & 33 preserved untouched** (`78` paired entity vs. paraphrase controls). |
| Multi-backbone, deep fusion, published baselines & FinBERT fine-tuning | `42`–`45` | `deep_fusion_multiseed_balanced.csv`, `multibackbone_rolling_backtest.csv`, `multibackbone_counterfactual_robustness.csv`, `published_architectures_comparison.csv`, `finbert_top2_finetune_check.csv` | Legacy `paper/` & `figures/` retired after consolidation into `final_research/`. |

---

## 2. Track 2 — `EARN_FinData_Starter/` (`step01`–`step30_validation_calibrated_v2.py`)

| Steps | Script(s) | Key Outputs | Status |
|---|---|---|---|
| Pilot & universe construction | `step01_verification/`, `step02`–`step16` | `outputs/step02..step16/*` | Preserved historical steps. |
| News coverage & Rule v2 relevance | `step17`–`step21` | `outputs/step17..step21/*` | Audited historical news coverage & 4-class relevance rule. |
| News47 fusion & SEC EDGAR bulk reconciliation | `step22`–`step27` | `outputs/step22..step27/*` (`sec_verified_earnings_audit.csv`, `sec_gaap_divergence_summary.csv`) | Reconciled Form 8-K Item 2.02 timestamps & SEC GAAP Diluted EPS. |
| Published baselines & Step 29 levers | `step28`–`step29` | `outputs/step28/*`, `outputs/step29/*` | Baseline comparisons & News46 PIT fundamentals + PCA(8) text. |
| Step 30 legacy / V1 / V2 clean | `step30_scaled_and_selective_accuracy.py`, `step30_validation_calibrated.py`, `step30_validation_calibrated_v2.py` | `scaled_and_selective_accuracy.csv` (superseded, preserved), `VALIDATION_CALIBRATED.csv`, `scaled_and_selective_accuracy_CLEAN_1TO1.csv`, `step30_duplicate_summary.csv`, `step30_pead_boundary_audit.csv` | `v2` is canonical (1-to-1 Item `2.02`, frozen matched validation thresholds, PEAD boundary audit). Metrics to be verified in Task 2 & Task 4. |

---

## 3. Final Consolidated Experiments — `final_research/experiments/` (`01`–`06`)

| Script | Responsibility | Produced Artifacts |
|---|---|---|
| `01_verify_data_and_quality.py` | Audits raw Kaggle earnings, Kaggle OHLCV, SEC zips, news archives, and classifies expectation variables. | `results/data_quality_audit_summary.json`, `dq_*.csv`, `expectation_variable_classification.csv`. |
| `02_build_track2_counterfactuals_and_dataset.py` | Builds 1-to-1 Item `2.02` event table, causal pre/post 20-day sequences, XBRL PIT features, FinBERT encodings, and `flan-t5-base` paraphrases + EntitySwap pairs. | `results/earn_fusion_events_table.csv`, `results/earn_fusion_dataset.npz`, `results/track2_counterfactual_pairs.csv`. |
| `03_train_and_evaluate_earn_fusion.py` | Trains & evaluates 9 model configs × 5 seeds (`42–46`) × 4 targets (`Immediate_Direction`, `Immediate_Excess_Direction`, `Immediate_BigMover_Volatility`, `PEAD_5d_Direction`). | `results/earn_fusion_summary_comparison.csv`, `per_seed_results.csv`, `paired_tests.csv`, `counterfactual_consistency.csv`, `selective_curves.csv`, `bigmover_test_predictions.csv`, `gate_weights.csv`, `models/*.pt`. |
| `04_generate_figures_and_tables.py` | Draws architecture/workflow/ablation/CF+calibration figures & writes LaTeX/CSV summary tables. | `figures/*.png` (4), `tables/tab_*` (4). |
| `05_fetch_sec_exhibit991.py` | Politely fetches official SEC Form 8-K Exhibit 99.1 press releases from EDGAR for all `1,773` Track 2 events (`98.87%` / `1,753` retrieved). | `results/sec_ex991_texts.csv`, `results/sec_ex991_cache.jsonl`. |
| `06_eval_ex991_pead.py` | Encodes `1,753` SEC Exhibit 99.1 texts via cached `ProsusAI/finbert` & runs 5-seed purged `PEAD_5d_Direction` comparison (`ECE: 0.1588 -> 0.0759`; `AUC 0.4815–0.5163`, `p >= 0.62`). | `results/sec_ex991_finbert_cache.npz`, `results/sec_ex991_pead_{per_seed,ablation}.csv`. |
