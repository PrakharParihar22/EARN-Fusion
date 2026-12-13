# DATA QUALITY, FINANCIAL-NEWS COVERAGE & EXPECTATION AUDIT REPORT

**Generated from verified local audit CSVs under `final_research/results/` and `EARN_FinData_Starter/outputs/step30/`.**

---

## 1. Earnings Data Quality (`earnings_latest.csv` & SEC EDGAR Reconciliation)

Source: [dq_earnings_quality_report.csv](../results/dq_earnings_quality_report.csv)

- **Raw Kaggle Universe (`earnings_latest.csv`):** `168,603` rows spanning `5,569` raw symbol strings from `2009-04-16` to `2021-06-14`.
- **Structural Defects Identified:**
  - `119` invalid symbol strings (non-standard tickers).
  - `32,387` (`19.21%`) missing actual EPS (`eps`).
  - `57,256` (`33.96%`) missing consensus estimates (`eps_est`).
  - `60,203` (`35.71%`) missing `release_time` globally — escalating to **`16,191 / 22,488` (`72.00%`) missing release times from `2020-01-01` onward**.
  - Duplicate `(symbol, event_date)` pairs in strict SEC matching: `34` duplicate SEC 8-K Item `2.02` filing assignments (`68` rows across `25` symbols) due to adjacent-day Kaggle duplicate announcements (`step30_duplicate_summary.csv`). Resolved cleanly by 1-to-1 closest-day matching (`0` equidistant ties).
- **GAAP vs. Non-GAAP & Consensus Discrepancies:**
  - SEC US-GAAP Diluted EPS agrees within `<= $0.02` with Kaggle `eps` on only `34.55%` (`415 / 1,201`) paired records (`step27`), while `61.62%` (`740`) show basis divergence and `3.83%` (`46`) reflect split-ratio restatements.
  - External pilot verification (`step13/consensus_sensitivity_AUDIT.csv`) confirms historical consensus varies across providers (`TSLA 2019-04-24`: `-0.686` Kaggle vs. `-0.99` TheStreet/FactSet vs. `-1.15` TechCrunch/FactSet; `GS 2013-01-16`: `3.45` Kaggle vs. `3.78` RTTNews).

---

## 2. Stock-Market Data Quality (`stock_prices_latest.csv` -> `news_universe_prices_clean.csv`)

Source: [dq_stock_market_quality_report.csv](../results/dq_stock_market_quality_report.csv)

- **News47 Cleaned OHLCV Panel:** `232,819` trading-day rows across `47` symbols (`1998-01-02` to `2021-06-11`).
- **Checks Verified:**
  - `0` duplicate `(symbol, date)` observations.
  - `0` non-positive closing prices; `0` missing volumes (`40` zero-volume rows retained with zero division guarded in `volume_ratio_20d`).
  - `37` split events detected and adjusted (`split_corrected_return = close * split_coefficient / prev_close - 1.0`); `18` extreme `>50%` single-day moves screened (`|ret_imm| > 0.35` screened in Step 30 / EARN event windows).
  - Precomputed 20-day LSTM tensor (`multibackbone_event_features.npz`): `2,031 / 2,031` valid sequences with `0` non-finite entries.

---

## 3. Financial-News Coverage & Relevance Audit (`historical_news/2017–2020_processed.json.xz`)

Sources: [dq_news_summary.csv](../results/dq_news_summary.csv), [dq_news_relevance_audit.csv](../results/dq_news_relevance_audit.csv), [dq_news_company_coverage_report.csv](../results/dq_news_company_coverage_report.csv), [dq_news_year_coverage_report.csv](../results/dq_news_year_coverage_report.csv), [dq_news_final_eligibility_report.csv](../results/dq_news_final_eligibility_report.csv)

- **Archive Breakdown:** `4,253` compressed news articles (`2017`–`2020`) expanded to `5,823` ticker-matched rows across `47` companies (`0` missing dates, `0` duplicate `(symbol, publish_date, title)` pairs).
- **Yearly Expansion:** `2017`: `682` (`113` DIRECT), `2018`: `552` (`170` DIRECT), `2019`: `1,994` (`626` DIRECT), `2020`: `2,595` (`371` DIRECT).
- **4-Class Relevance Distribution (`5,823` total):** Only `1,280` (`21.98%`) are `DIRECT`, alongside `1,129` (`19.39%`) `INDIRECT`, `2,042` (`35.07%`) `IRRELEVANT`, and `1,372` (`23.56%`) `UNCERTAIN`.
  - Short-ticker false positives dominate irrelevant matches: e.g., `T` (AT&T) matches `773` articles yet only `14` (`1.81%`) are `DIRECT`, whereas `AAPL` has `330 / 710` (`46.48%`) `DIRECT`.
- **Event-Level Pre-Event Eligibility (`2,031` events across News47):**
  - `1,757 / 2,031` (`86.51%`) have zero matched news in the 30-day pre-event window (`train`: `1,484` missing / `94` covered; `validation`: `81` missing / `105` covered; `test`: `192` missing / `75` covered).
  - Strictly `DIRECT` 30-day pre-event coverage spans `117` events (`train: 30`, `validation: 56`, `test: 31`) across `26` companies; `DIRECT` 7-day coverage spans `64` events (`14 / 37 / 13`).

---

## 4. Step 30 V2 Audited Universe & Boundary Check

Sources: `EARN_FinData_Starter/outputs/step30/scaled_universe_summary_V2.csv`, `step30_duplicate_summary.csv`, `step30_pead_boundary_audit.csv`

- Filtering strictly to Form `8-K` / `8-K/A` Item `2.02` filings (`acceptanceDateTime` pre/post ET session) and resolving `34` duplicate filing matches (`0` equidistant ties) yields **`14,372` clean SEC-verified events across `364` firms** (`train: 11,183`, `validation: 1,278`, `test: 1,911`; News46 subset: `1,383 / 159 / 232`).
- Zero (`0`) training PEAD targets cross into validation (`>= 2019-01-01`), and zero (`0`) validation PEAD targets cross into test (`>= 2020-01-01`).
