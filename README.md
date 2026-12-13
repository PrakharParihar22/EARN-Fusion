# EARN-Fusion: Expectation-Aware Financial Reasoning with Counterfactual Consistency for Stock Prediction

Unified two-track empirical investigation combining a leakage-clean daily stock-news counterfactual benchmark (**Track 1:** `Financial-News-Semantic-Audit`, `4,686` rows across 12 U.S. equities) and a strictly audited SEC EDGAR Form 8-K Item 2.02 earnings-announcement & XBRL benchmark (**Track 2:** `EARN_FinData_Starter` & `final_research/`, `1,773` 1-to-1 events across 42 active firms from 46 CIK candidates, scaled cleanly to `14,372` events across `364` firms).

---

## Quick Verification & Interactive Web App

```bash
pip install -r requirements.txt
# Optional for live 3-branch PyTorch + FinBERT inference inside Streamlit:
pip install -r requirements-research.txt

python -B show_supervisor_results.py
python -B -m streamlit run app.py
python -B -m unittest discover -s final_research/tests -v
```

To deploy summary benchmarks online on [share.streamlit.io](https://share.streamlit.io/), point Streamlit Cloud to `app.py` (when `torch`/`transformers` are not installed, the dashboard falls back gracefully to the precomputed summary CSVs and 300-DPI figures without requiring multi-GB raw data archives).

### Key Audited Findings (`final_research` & Step 30 V2 1-to-1 Item 2.02)

| Track / Target | Model / Regime | Test `n` | Accuracy | ROC-AUC |
|---|---|---:|---:|---:|
| Track 1 Daily News (next-day direction) | `LateFusion_Equal` | 688 | 53.20% | 0.538 |
| Track 1 Daily News (5-seed DeepFusion) | Balanced BCE (`seeds 42–46`) | 688 | 48.63% | 0.491 |
| Track 2 EARN-Fusion `Immediate_Direction` | `3_Market_LSTM` / `9_Full_With_CF` (5-seed) | 231 | 56.80% / 54.89% | 0.558 / 0.538 |
| Track 2 EARN-Fusion `Immediate_BigMover_Volatility` | `6_FinBERT_LSTM_EARN_Concat` (5-seed, `p < 0.001` vs `0.50`) | 231 | 63.55% | **0.7055** |
| Track 2 EARN-Fusion `Immediate_BigMover_Volatility` | `8_Full_No_CF` Gated (`0.6865` AUC, Top-15% Sel `ECE=0.045`) | 47 | **82.98%** | 0.830 (ens `0.6961`) |
| Track 2 Scaled364 `Immediate_BigMover_Volatility` (News46) | `100%` Full / `32.8%` Val-Frozen Cov | 232 / 76 | 66.38% / **80.26%** | 0.728 / 0.768 |
| Track 2 Scaled364 `Immediate_BigMover_Volatility` (All364) | `100%` Full / `14.9%` Val-Frozen Cov | 1,911 / 285 | 64.52% / **77.19%** | 0.682 / 0.740 |
| Counterfactual Stability (`n=73` Pre-Filing Pairs) | `9_Full_With_CF` (`PIT PEAD` `|Δp|`: `0.0476 -> 0.0030`) | 73 | 3.29% Flip Rate | **15.7x** Drift Cut |
| Bottleneck 2 Test (`1,753/1,773` SEC Exhibit 99.1) | `8_Full_No_CF` (`PIT PEAD_5d`, `98.87%` press releases) | 231 | 50.82% (AUC 0.515) | ECE `0.0943 -> 0.0769` |

![EARN-Fusion Three-Branch Architecture](final_research/figures/fig_earn_fusion_architecture.png)

---

## Repository Structure

1. **[final_research/](final_research/)** — Final 3-Branch `EARN-Fusion` Architecture, Data Audits, Paper & Tests
   - `src/`: Modular PyTorch 3-branch `EARNFusionClassifier` (`earn_fusion.py`), PIT XBRL (`acceptanceDateTime < 16:00 ET`) & split validators (`data_utils.py`), bootstrap/calibration/validation-frozen metrics (`metrics.py`), and live Streamlit inference engine (`live_inference.py`, defaulting to `results_pit_pead/` + `models_pit_pead/`).
   - `experiments/`: Sequential verification (`01`), PIT dataset & counterfactual builder (`02`), 9-way × 5-seed × 4-horizon trainer/evaluator (`03`), figure/table exporter (`04`), polite SEC EDGAR Exhibit 99.1 fetcher (`05`, `98.87%` / `1,753/1,773`), PEAD Exhibit 99.1 ablation (`06`), and PIT-clean PEAD retrain/verification (`07`: masking `93` post-`16:00 ET` XBRL filings while preserving all `1,773` events).
   - `models/`, `results/`, `figures/`, `tables/`, `paper/`, `submission_ready/`: Preserved baseline snapshots; corrected PIT-PEAD outputs stored separately in `results_pit_pead/`, `models_pit_pead/`, `figures_pit_pead/`, `tables_pit_pead/`, and `submission_ready_pit_pead/`.
   - `tests/`: Automated leakage, PIT, and metric recalculation tests (`python -B -m unittest discover -s final_research/tests -v`).

2. **[FINAL_VERIFICATION/](FINAL_VERIFICATION/)** — Independent Verification & Release Audit (`16` reports)
   - Full line-by-line data, SEC, PEAD, model-attribution, statistical, counterfactual/invariance, audit reconciliation (`AUDIT_RECONCILIATION.md`), reproducibility (`REPRODUCIBILITY_REPORT.md`), shareable release manifest (`RELEASE_MANIFEST.md`), and supervisor assessment (`FINAL_SUPERVISOR_REPORT.md`).

2. **[Financial-News-Semantic-Audit/](Financial-News-Semantic-Audit/)** — Track 1: Daily News & Counterfactual Audits
   - `experiments/01`–`45`: Leakage removal (`4,771` → `4,686` daily observations across 12 U.S. equities, `2021–2022`), rolling temporal backtests, structural ablation controls (`n = 2,287`), and paired `EntitySwap` vs. `Paraphrase` counterfactual audits (`n = 78`, preserving `Exp 32` & `33`).
   - `experiments/42_multibackbone_multiseed_robustness.py`: 5-seed balanced `DeepFusion` check and multi-backbone rolling backtest + counterfactual audit (`ProsusAI/finbert`, `distilbert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2`).
   - `experiments/44_published_baselines_comparison.py`: 5-seed head-to-head comparison of Chen (2024), StockNet (2018), MAN-SF (2020), and HAN (2018) architectures plus target-leakage diagnostic.
   - `experiments/45_finetune_finbert_top2.py`: End-to-end top-2-layer FinBERT fine-tuning ablation.

3. **[EARN_FinData_Starter/](EARN_FinData_Starter/)** — Track 2: SEC-Verified Earnings-News Pipeline (`step01`–`step30`)
   - `step01_verification/` & `step02`–`step16`: External EPS provenance pilot, split-corrected OHLCV audit, and market-only baselines.
   - `step17`–`step21`: Cross-archive news coverage audit & 4-class company news relevance filter (`21.98%` `DIRECT` across `5,823` matches).
   - `step22`–`step27`: Expansion to News47 (`2,031` events), multi-backbone pre-event embeddings, SEC EDGAR bulk Form 8-K Item 2.02 (`acceptanceDateTime` in ET) & US-GAAP Diluted EPS reconciliation (`34.55%` match across `1,201` paired filings).
   - `step28`–`step30` & `step30_validation_calibrated_v2.py`: Published baselines reproduction, PIT SEC XBRL features, and audited 1-to-1 Item 2.02 364-company scaling (`14,372` clean events, `0` PEAD boundary crossings, frozen validation thresholds -> `scaled_and_selective_accuracy_CLEAN_1TO1.csv`).

---

## Reproducing the Core Final Pipeline

```bash
python -B EARN_FinData_Starter/step30_validation_calibrated_v2.py
python -B final_research/experiments/01_verify_data_and_quality.py
python -B final_research/experiments/02_build_track2_counterfactuals_and_dataset.py --out-dir final_research/results_pit_pead
python -B final_research/experiments/07_retrain_pit_pead.py
python -B final_research/experiments/04_generate_figures_and_tables.py --res-dir final_research/results_pit_pead --fig-dir final_research/figures_pit_pead --tab-dir final_research/tables_pit_pead --strict-et-text
python -B -m unittest discover -s final_research/tests -v
```

## License

Code in this repository is released under the [MIT License](LICENSE). Third-party financial datasets (`earnings_latest.csv`, `stock_prices_latest.csv`, SEC EDGAR bulk archives, and historical news archives) remain subject to their respective source terms.
