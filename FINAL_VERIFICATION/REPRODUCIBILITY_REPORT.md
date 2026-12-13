# REPRODUCIBILITY REPORT — Software Testing, Determinism & Fresh-Laptop Audit

**Verification Date:** 2026-12-06  

---

## 1. Software Verification Results

| Check Type | Scope Checked | Result |
|---|---|---|
| **Python AST / Syntax Check** | `14` active files (`final_research/{src,experiments,tests}/*.py`, `app.py`, `show_supervisor_results.py`, `step30_validation_calibrated_v2.py`) | **14 / 14 PASS** (`0` syntax errors). |
| **Unit & Leakage Tests** (`python -B -m unittest discover -s final_research/tests -v`) | `test_earn_fusion_and_leakage.py` (data split boundaries, PEAD purge, matched-period XBRL `pit_net_margin`, train-only scaling, variant forward shapes, `format_p_value`, validation-frozen selective thresholds) + `test_qa_integrity.py` (historical preservation, Step 30 V2 schema, `r_pre < 0.25` vs `r_post > 0.90` correlation check, independent `roc_auc_score` / `accuracy_score` recalculation vs `earn_fusion_bigmover_test_predictions.csv`). | **11 / 11 PASS** (`0.342s–0.456s`). *(Tests verify invariants & saved predictions cleanly without retraining from scratch.)* |
| **Seed Determinism Check** | Two independent initializations + forward passes of `EARNFusionClassifier` (`seed = 42`, gated 3-branch) | Max output diff = **`0.00000000` (`0.0`)**. |
| **Checkpoint Forward-Pass Check** | All `8` saved `.pt` checkpoints (`final_research/models/*_seed42.pt`) evaluated across `n = 231` test events via `live_inference.EARNFusionEngine` | Max ROC-AUC diff vs `earn_fusion_per_seed_results.csv` = **`0.0` (`1.11e-16`)**. |
| **LaTeX Cross-Ref Check** | `\label` vs `\ref` + quote/backtick check in `final_research/paper/manuscript.tex` | `missing_refs: set()`, `single_backticks_in_tex: 0`. |
| **CLI & Streamlit Integration** | `show_supervisor_results.py` + `streamlit.testing.v1.AppTest` across all 5 pages of `app.py` | Clean execution (`0` page exceptions). |

---

## 2. Fresh-Machine Reproducibility Gaps Disclosed

1. **Pre-Cached HuggingFace Models (`local_files_only=True`):** Scripts `02_build_track2_counterfactuals_and_dataset.py` and `live_inference.py` load `ProsusAI/finbert`, `sentence-transformers/all-MiniLM-L6-v2`, and `google/flan-t5-base` with `local_files_only=True`. On a fresh laptop without those cached snapshots, users must run once online with `local_files_only=False` (or pre-download via `huggingface-cli`) OR start directly from the shipped `final_research/results/earn_fusion_dataset.npz` (`3.06 MB`) + `models/*.pt`.
2. **Large External Raw Archives:** `stock_prices_latest.csv` (`2.09 GB`), `submissions.zip` (`1.58 GB`), `companyfacts.zip` (`1.43 GB`), `earnings_latest.csv` (`8.88 MB`), and `historical_news/*.json.xz` (`5.74 MB`) are excluded from Git (`.gitignore`); instructions & filenames are documented in `DATASET_PROVENANCE.md` & `README.md`.
3. **REPRODUCIBILITY Guide Fixed:** Caught and fixed two stale filenames in `final_research/REPRODUCIBILITY.md` (`step30_validation_calibrated.py -> step30_validation_calibrated_v2.py` and `01_data_quality_and_expectation_audit.py -> 01_verify_data_and_quality.py`).
4. **PDF Compilation:** External Overleaf/TeX Live 2026 compiler required for PDF generation (`pdflatex`/`xelatex` absent locally; zero `.pdf` files stored inside repo per user policy).
