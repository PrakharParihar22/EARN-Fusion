# EARN-Fusion: Expectation-Aware Financial Reasoning with Counterfactual Consistency for Stock Prediction

This `final_research/` package consolidates the audited, reproducible implementation, data documentation, unit & leakage tests, three-branch `EARN-Fusion` architecture, 9-way benchmark comparisons, counterfactual consistency evaluations, official SEC Exhibit 99.1 PEAD press-release expansion (`05`–`06`), verified figures/tables, and final manuscript artifacts—while preserving all historical Track 1 (`Financial-News-Semantic-Audit/experiments/01–45` on Chen et al.'s 12-stock corpus, including Experiments `32` & `33`) and Track 2 (`EARN_FinData_Starter/step01–step30`) outputs untouched.

## Directory Layout

- `src/`: Modular Python modules (`data_utils.py`, `earn_fusion.py`, `metrics.py`, `live_inference.py`).
- `configs/`: Reproducible experiment hyperparameters, chronological split boundaries, and expectation classification config (`experiment_config.json`).
- `data_documentation/`: Source provenance, PIT timestamp rules, and expectation variable taxonomy (`DATA_PROVENANCE.md`).
- `experiments/`: Sequential verification (`01`), PIT dataset & counterfactual builder (`02` enforcing `acceptanceDateTime_ET < react_close_date 16:00:00 ET`), 9-way 5-seed `EARN-Fusion` trainer/evaluator (`03`), figure/table exporter (`04`), polite SEC Exhibit 99.1 fetcher (`05`, `1,753/1,773` = `98.87%` coverage), PEAD Exhibit 99.1 ablation (`06`), and PIT-clean PEAD retraining (`07`: masking `93` post-`16:00 ET` XBRL filings, Ex99.1 `8_Full_No_CF` ECE `0.0943 -> 0.0769`, AUC `0.4815–0.5233`).
- `models/`, `results/`, `figures/`, `tables/`, `submission_ready/`: Preserved pre-correction baselines & prior submission bundle.
- `models_pit_pead/`, `results_pit_pead/`, `figures_pit_pead/`, `tables_pit_pead/`, `submission_ready_pit_pead/`: Corrected PIT PEAD (`303` valid XBRL events, `93` masked `62/17/14`) artifacts, retrained PEAD checkpoints (`5, 6, 8, 9`), and IEEE submission bundle (`manuscript.tex` + `figures/*.png` + `AUDIT_REPORT.md`).
- `logs/`: Execution logs and verification transcripts.
- `tests/`: Unit and zero-leakage validation tests (`python -m unittest discover -s final_research/tests`).
- Key Top-Level & Verification Documents: `REPRODUCIBILITY.md`, `LIMITATIONS.md`, `FINAL_RESEARCH_AUDIT.md`, repo-root `PROJECT_COMPLETION_AUDIT.md` (baseline snapshot), and [`../FINAL_VERIFICATION/`](../FINAL_VERIFICATION/) (`16` independent audit reports).
