# DATASET PROVENANCE — Independent Inspection Record

**Inspection Date:** 2026-12-06  
**Scope:** Raw third-party archives, Track 1 derived datasets, Track 2 SEC EDGAR & historical news archives, and `final_research` processed tensors.

---

## 1. Raw Data Assets Observed on Disk

| Dataset | Exact Path | Exact Size | Provenance & Licensing Status | Independent Caveats |
|---|---|---|---|---|
| **Kaggle Stock Prices** | `EARN_FinData_Starter/data/stock_prices_latest.csv` | `2,085,061,697 B` (~`1.94 GiB` / `2.09 GB` decimal) | Public Kaggle US Historical Stock Prices archive (daily OHLCV + split coefficient). | Third-party license; too large for Git/release; must be fetched externally. Requires split adjustment checks (Step 06/22/30). |
| **Kaggle Earnings Calendar / EPS** | `EARN_FinData_Starter/data/earnings_latest.csv` | `8,877,271 B` (`8.47 MiB` / `8.88 MB`) | Public Kaggle earnings CSV (`actual_eps`, `eps_est`, `release_time`, `qtr`). | Third-party dataset; contains un-timestamped `eps_est`, mixed GAAP/Non-GAAP `actual_eps`, missing post-2019 `release_time`, and adjacent-day duplicates. Cannot substitute for PIT IBES consensus. |
| **SEC EDGAR Submissions** | `EARN_FinData_Starter/data/submissions.zip` | `1,579,302,007 B` (`1.47 GiB` / `1.58 GB`) | Public SEC EDGAR bulk company submission JSON archive (CIK-keyed). | Public domain US SEC data; contains `form`, `items` (e.g. `2.02`), `filingDate`, and UTC `acceptanceDateTime`. Excluded from Git due to size (`*.zip`). |
| **SEC EDGAR CompanyFacts** | `EARN_FinData_Starter/data/companyfacts.zip` | `1,429,790,304 B` (`1.33 GiB` / `1.43 GB`) | Public SEC EDGAR bulk US-GAAP XBRL JSON archive (`Revenues`, `NetIncomeLoss`, `EarningsPerShareDiluted`, etc.). | `filed` attribute is calendar date-only (no intraday HH:MM:SS timestamp). Strict `< cutoff_date` rule prevents same-day look-ahead leakage. |
| **Historical Financial News (2017–2020)** | `EARN_FinData_Starter/data/historical_news/2017..2020_processed.json.xz` | `5,742,852 B` total (`4` archives) | Compressed historical article JSON archives (`title`, `maintext`, `publish_date`, ticker links). | Third-party copyrighted news snippets (`*.json.xz` gitignored); sparse firm coverage and high ticker-match noise (`~22% DIRECT` to be independently verified in Task 2). |
| **Track 1 Raw Stock/News Data (Chen et al., 2024)** | `Financial-News-Semantic-Audit/data/raw/` | `13` subdirs (`AAPL` `102` items + `11` tickers × `2` items + `chen_original` `10` items) | Derived from Chen et al. (2024) 12-stock daily news-and-price benchmark (`AAPL, AMT, ATVI, BIO, JNJ, NDAQ, NFLX, NVDA, PLD, SBUX, SCHW, TSLA`, `2021–2022`). | Preserved intact from Track 1 experiments `01–45`. |
| **Historical Point-in-Time Analyst Consensus (I/B/E/S / FactSet)** | *(Not present locally; only small verification CSVs `eps_point_in_time_verification_cleaned.csv`, `eps_verification_with_historical_candidates.csv`, `step01_verification/`)* | N/A | Proprietary institutional consensus snapshots unavailable locally. | **Verified Hard Blocker:** Any expectation variable derived from SEC XBRL (`pit_eps_expected_srw`, `pit_eps_sue_4q`, etc.) is strictly a trailing/seasonal accounting proxy — **never institutional analyst consensus**. |

---

## 2. Derived Processed Artifacts & Tensor Provenance

- **Track 1 Processed Data (`Financial-News-Semantic-Audit/data/processed/`):** `19` top entries (`all_stocks_with_split_clean.csv`, `all_stocks_finbert_embeddings_clean.npz`, `all_stocks_market_sequences_clean.npz`, `unique_daily_headline_finbert_cache.npz`).
- **Track 2 Step 24 Precomputed Multi-Backbone Features:** `EARN_FinData_Starter/outputs/step24/multibackbone_event_features.npz` (and `outputs/step22/news_universe_prices_clean.csv`, `all_news_classified_2017_2020.csv`).
- **Final Consolidated Track 2 Dataset (`final_research/results/`):**
  - `earn_fusion_events_table.csv` (`979,885 B`) + `earn_fusion_dataset.npz` (`3,056,297 B`): rebuilt by `02_build_track2_counterfactuals_and_dataset.py` using Form 8-K/8-K/A Item 2.02 1-to-1 events, causal pre/post 20-day price sequences, matched-period XBRL `filed_date < cutoff_date`, pre-filing news `publish_date < filing_date`, `ProsusAI/finbert` encodings, and `google/flan-t5-base` paraphrases.
  - Exact row counts, target boundaries, sequence causality, and XBRL date compliance remain **subject to independent verification in Task 2 (Section 5)**.
- **Official SEC Exhibit 99.1 Post-Filing Extension (`final_research/results/`):**
  - `sec_ex991_texts.csv` + `sec_ex991_finbert_cache.npz` + `sec_ex991_pead_{per_seed,ablation}.csv`: fetched politely from SEC EDGAR (`05_fetch_sec_exhibit991.py`) for `1,753 / 1,773` (`98.87%`) 1-to-1 Item 2.02 events and encoded locally with cached `ProsusAI/finbert` (`06_eval_ex991_pead.py`).
