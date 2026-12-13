# WORKSPACE INVENTORY — EARN-Fusion Independent Verification

**Inspection Date:** 2026-12-06  
**Project Root:** `C:\Users\Prakhar Parihar\OneDrive\Desktop\Stock Market (Data Clinic)\EARN_Fusion_Research\`

---

## 1. Top-Level Structure

| Path | Type | Count / Size | Role / Currency |
|---|---|---|---|
| `README.md` | File | `6,197 B` | Primary repository documentation (updated to final Track 1 + `final_research/` + Step 30 V2 metrics). |
| `app.py` | File | `31,636 B` | Consolidated Streamlit interactive research walkthrough & live PyTorch/FinBERT runner (`.streamlit/config.toml`). |
| `show_supervisor_results.py` | File | `6,086 B` | Supervisor CLI benchmark summary printer reading verified CSVs across Track 1, `final_research`, and Step 30 V2. |
| `requirements.txt` / `requirements-research.txt` | Files | `149 B` / `219 B` | Lightweight dashboard runtime vs. full ML/PyTorch/Transformers research dependencies. |
| `.gitignore` / `.vscode/settings.json` / `LICENSE` | Files | `2,379 B` / `json` / `1,085 B` | Git ignore rules (excludes `*.pdf`, `*.pt`, multi-GB raw zips/CSVs), IDE extraPaths, MIT license. |
| `PROJECT_COMPLETION_AUDIT.md` | File | `21,111 B` | Historical initial baseline audit snapshot (pre-Step30 V2 & `final_research/`; top notice points to `FINAL_RESEARCH_AUDIT.md`). |
| `PAPER_EVIDENCE_AUDIT.md` | File | `39,382 B` | Line-by-line audit of the baseline 7-page manuscript prior to `EARN-Fusion` / Step 30 V2 revisions. |
| `final_research/` | Directory | `66` files, `11.20 MB` | Consolidated 3-branch `EARN-Fusion` code, configs, 8 `.pt` checkpoints, `28` result files, `4` tables, `4` figures, `2` test suites, `manuscript.tex`. |
| `EARN_FinData_Starter/` | Directory | `148` files, `5,072.90 MB` | Track 2 data archives (`4,872.14 MB`), `step01`–`step30_validation_calibrated_v2.py`, outputs (`200.48 MB`), `stage1_legacy/` (`8` files). |
| `Financial-News-Semantic-Audit/` | Directory | `9,784` files, `200.38 MB` *(excl. `research_env/`)* | Track 1 12-stock daily news/counterfactual experiments (`01`–`45`), results (`26` files), semantic audits (`37` files), models (`14` files). Legacy `paper/` & `figures/` removed cleanly. |

*(Note: `step18_verification/` was previously consolidated into `EARN_FinData_Starter/step01_verification/` (`4` files, `0.01 MB`); git status shows legacy removals + renamed Track 1/Track 2 scripts pending commit.)*

---

## 2. Script Versioning & Latest Canonical Pipelines

### Latest Track 2 Step 30 Scripts (Under `EARN_FinData_Starter/`)
- **Superseded Original:** `step30_scaled_and_selective_accuracy.py` (`21,129 B`) → wrote `outputs/step30/scaled_and_selective_accuracy.csv` (`6,361 B`) — **Preserved untouched**.
- **Intermediate Validation-Calibrated:** `step30_validation_calibrated.py` (`23,958 B`) → `outputs/step30/scaled_and_selective_accuracy_VALIDATION_CALIBRATED.csv` (`8,006 B`; pre-Item 2.02 snapshot archived in `outputs/step30/archive_pre_item202/scaled_and_selective_accuracy_VALIDATION_CALIBRATED_pre_item202.csv`, `8,053 B`).
- **Latest Canonical Step 30 V2:** `step30_validation_calibrated_v2.py` (`20,364 B`) → produced:
  - `outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv` (`9,865 B`)
  - `outputs/step30/scaled_universe_summary_V2.csv` (`132 B`)
  - `outputs/step30/scaled_ticker_cik_map.csv` (`6,678 B`)
  - `outputs/step30/step30_duplicate_summary.csv` (`214 B`)
  - `outputs/step30/step30_event_matching_duplicates_audit.csv` (`35,737 B`)
  - `outputs/step30/step30_pead_boundary_audit.csv` (`119 B`)

### Final Consolidated Code & Artifacts (`final_research/`)
- **Source (`src/`):** `__init__.py`, `data_utils.py`, `earn_fusion.py`, `metrics.py`, `live_inference.py`.
- **Experiments (`experiments/`):** `01_verify_data_and_quality.py`, `02_build_track2_counterfactuals_and_dataset.py`, `03_train_and_evaluate_earn_fusion.py`, `04_generate_figures_and_tables.py`.
- **Checkpoints (`models/`):** `8` `.pt` files (~`618 KB` each; `seed42`) covering `8_Full_No_CF_Consistency` and `9_Full_With_CF_Consistency` across all 4 targets (`Immediate_BigMover_Volatility`, `Immediate_Direction`, `Immediate_Excess_Direction`, `PEAD_5d_Direction`).
- **Manuscript Source (`paper/`):** `manuscript.tex` (canonical LaTeX source; **zero `.pdf` files stored inside repository** per explicit user policy, compiled PDFs retained externally) and `manuscript_baseline_backup.tex` (verbatim backup of earlier Track 1 manuscript).
- **Results (`results/`):** `earn_fusion_events_table.csv` (`979,885 B`), `earn_fusion_dataset.npz` (`3,056,297 B`), `earn_fusion_summary_comparison.csv` (`14,010 B`), `earn_fusion_per_seed_results.csv` (`46,024 B`), `earn_fusion_paired_tests.csv` (`3,104 B`), `earn_fusion_counterfactual_consistency.csv` (`6,168 B`), `earn_fusion_selective_curves.csv` (`17,992 B`), `earn_fusion_bigmover_test_predictions.csv` (`11,524 B`), `earn_fusion_gate_weights.csv` (`1,327 B`), `track2_counterfactual_pairs.csv` (`64,102 B`), `data_quality_audit_summary.json` (`1,684 B`), `dq_*.csv`, `expectation_variable_classification.csv`, plus `archive_drift_seq_leak/` preserving the caught look-ahead diagnostic.
