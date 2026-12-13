# EARN-Fusion Pipeline (`EARN_FinData_Starter`)

Timing-safe, SEC EDGAR-verified earnings-announcement & historical-news benchmark (**Track 2**).

## Required Data Files (`data/`)

Place source archives in `EARN_FinData_Starter/data/` (ignored by git):
- `earnings_latest.csv` & `stock_prices_latest.csv` (Kaggle US Historical Stock Prices with Earnings Data)
- `historical_news/2017_processed.json.xz` – `2020_processed.json.xz`
- SEC EDGAR bulk archives: `submissions.zip` & `companyfacts.zip`

## Pipeline Overview (`step01`–`step30`)

| Steps | Module | Description |
|---|---|---|
| `step01_verification/` | Primary-source pilot | External EPS provenance gate across 7 TSLA events (`check_pilot.py`). |
| `step02`–`step13` | Event & price audit | Universe expansion, split-corrected price validation, timing-safe $t_{+1}\!\to\!t_{+2}$ drift targets, and EPS sensitivity checks. |
| `step14`–`step16` | Market baselines | Logistic, Gradient-Boosted, and 20-day LSTM market baselines. |
| `step17`–`step21` | News alignment & relevance filter | Cross-archive audit (`5,823` articles, `21.98%` `DIRECT`), 4-class relevance classifier, and v1 error analysis. |
| `step22`–`step25` | 47-stock multimodal fusion | Expansion to News47 (`2,031` raw audited events), pre-event (`publish_date < entry_date`) embeddings across FinBERT/DistilBERT/MiniLM, 5-seed deep fusion, and counterfactual news ablations. |
| `step26`–`step27` | SEC EDGAR bulk reconciliation | Form 8-K Item 2.02 `acceptanceDateTime` timestamp rescue (`99.46%` agreement; `313` unknown times rescued), GAAP Diluted EPS reconciliation (`34.55%` match across `1,201` paired filings), and immediate reaction vs. drift benchmark. |
| `step28`–`step30` & `step30_validation_calibrated_v2.py` | Literature baselines, signal levers & clean 1-to-1 scaling | Reproduced Chen (2024)/StockNet/MAN-SF/HAN baselines, point-in-time SEC XBRL fundamentals, and audited 1-to-1 Form 8-K Item 2.02 scaling across **364 companies (`14,372` clean events, `0` PEAD crossings)** with validation-frozen thresholds (`80.26%` News46 / `77.19%` All364 BigMover Acc in `outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv`). Legacy `step30_scaled_and_selective_accuracy.py` outputs are preserved untouched for audit traceability. |
| `stage1_legacy/` | Archived exploratory scripts | Early pre-pipeline feasibility scripts (`prepare_earn_data.py`, `validate_release_times.py`, etc.). |

## Running Key Verification & Benchmarks

```bash
cd EARN_FinData_Starter
python step20_news_relevance_filter.py --run-all
python step26_sec_edgar_verification.py
python step27_sec_verified_fusion_benchmark.py
python step29_improved_signals_and_horizons.py
python step30_validation_calibrated_v2.py
```
