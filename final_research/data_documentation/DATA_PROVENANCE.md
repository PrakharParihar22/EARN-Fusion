# DATA PROVENANCE & POINT-IN-TIME COMPLIANCE RECORD

## 1. Raw Data Sources Inventory

| Asset | Local Path | Size / Scale | Date Coverage | Source / Attribution | PIT & Provenance Status |
|---|---|---|---|---|---|
| Kaggle US Historical Earnings | `EARN_FinData_Starter/data/earnings_latest.csv` | `8.88 MB` (`168,603` rows, `5,569` symbols) | `2009-04-16` to `2021-06-14` | Public Kaggle US Historical Stock Prices with Earnings Data | `date` & `symbol` used only as alignment anchors; **`eps_est` and `eps` quarantined** from causal models (`57,256` missing estimates, `32,387` missing actuals, `60,203` missing release times, unverified timestamps & mixed GAAP/Non-GAAP basis). |
| Kaggle Daily Stock Prices | `EARN_FinData_Starter/data/stock_prices_latest.csv` | `2.09 GB` (cleaned `news_universe_prices_clean.csv`: `232,819` rows, `47` symbols) | `1998-01-02` to `2021-06-11` | Same public Kaggle OHLCV + split coefficient archive | Split-adjusted (`split_corrected_return = close * split_coef / prev_close - 1.0`), verified zero duplicate `(symbol, date)`, zero non-positive closes. |
| SEC EDGAR Submissions | `EARN_FinData_Starter/data/submissions.zip` | `1.58 GB` | Bulk EDGAR JSONs through archive snapshot | Official SEC EDGAR public bulk archive | **Authoritative release timestamp source**: filters strictly to `form in {"8-K", "8-K/A"}` with Item `2.02` (in validated Step 30 & `EARN-Fusion`), converting UTC `acceptanceDateTime` to `America/New_York` (`pre < 09:30`, `post >= 16:00`). |
| SEC EDGAR CompanyFacts (XBRL) | `EARN_FinData_Starter/data/companyfacts.zip` | `1.43 GB` | Bulk US-GAAP XBRL tags | Official SEC EDGAR public bulk archive | **Authoritative historical fundamental source**: strictly quarterly (`65 <= end - start <= 115` days), filtered by `filed_date < cutoff_date` with matched-period (`ni.period_end == rev.period_end`) net margin. Limitation: `filed` in XBRL JSON is date-only (`YYYY-MM-DD`, no intraday time). |
| Historical Financial News | `EARN_FinData_Starter/data/historical_news/{2017..2020}_processed.json.xz` | `5.74 MB` (`4,253` raw articles -> `5,823` ticker matches across `47` symbols) | `2017`–`2020` | Processed Reuters/financial news archive | Filtered strictly by `publish_date < entry_date`; 4-class relevance audit shows only `1,280 / 5,823 = 21.98%` `DIRECT` relevance (`117 / 2,031` events with `direct_30d`, `274` with `all_30d`). |
| Track 1 Daily News Dataset | `Financial-News-Semantic-Audit/data/processed/all_stocks_with_split_clean.csv` | `4,686` rows (`12` equities: `3,322 / 676 / 688`) | `2021`–`2022` | Cleaned 12-equity daily news & OHLCV dataset (post-85 duplicate removal from `4,771`) | Cross-split duplicate headlines removed (`Exp 11–12`), verified chronological next-day direction targets (`Exp 20`). |

---

## 2. Expectation Variable Classification (Section 6 Policy)

Every expectation-related input in `EARN-Fusion` is explicitly classified and restricted to its verified prediction mode:

1. **Verified Point-in-Time:** `hist_4q_abs_move`, `hist_4q_abs_std` (strictly prior announcement moves), `pit_days_since_filing`, `imm_return` & `imm_abs_return` (**post-announcement mode only**), `sec_release_session` (`pre`/`post` flag **masked to `0` in strict pre-announcement mode** to prevent intraday timing leak).
2. **Derived from Reported Financial Information (Strictly `filed_date < cutoff_date`):**
   - `pit_eps_last`: Most recent PIT-filed US-GAAP Diluted EPS.
   - `pit_eps_expected_srw`: Seasonal random-walk expected EPS proxy ($\text{EPS}_{q-4}$) — **explicitly documented as a trailing accounting proxy, never claimed to be institutional Wall Street consensus**.
   - `pit_eps_yoy_diff`, `pit_eps_sue_4q`, `pit_rev_yoy_growth`, `pit_net_margin` (period-matched NI / Revenue).
3. **Historical but NOT Point-in-Time Verified (Quarantined):**
   - Kaggle `eps_est` and `actual_eps`: Lack estimate publication timestamps, suffer retrospective updates, and agree with SEC US-GAAP Diluted EPS within `<= $0.02` on only `34.55%` (`415 / 1,201`) paired records. Excluded from all primary causal models.
4. **Unavailable (External Proprietary Data Blocker):**
   - Point-in-time institutional analyst consensus EPS timeseries (IBES / FactSet / Zacks), quantitative management guidance, and pre-announcement estimate revisions. `EARN-Fusion` explicitly provides a binary consensus availability slot (`cons_avail = 0.0` in current public-data experiments) so verified consensus feeds can be integrated without changing architecture when licensed.

---

## 3. Prediction Timestamp Definitions

- **Pre-Announcement Mode** (`Immediate_Direction`, `Immediate_Excess_Direction`, `Immediate_BigMover_Volatility`): Prediction timestamp is the prior regular market close $t_{\text{pre}}$ strictly preceding SEC Form 8-K Item 2.02 arrival. Permitted inputs: $t \le t_{\text{pre}}$ market data, `publish_date < entry_date` news, and SEC XBRL facts with `filed_date < filing_date`. Zero actual announcement EPS, zero realized announcement return, and masked release session (`0`).
- **Post-Announcement Mode** (`PEAD_5d_Direction`): Prediction timestamp is the first post-announcement market close $t_{\text{post}}$ following the Form 8-K Item 2.02 immediate reaction. Permitted inputs add realized `imm_return`, `imm_abs_return`, `is_post_session`, and any SEC XBRL EPS update filed `<= t_post`. Target spans sessions $t_{\text{post}+1} \dots t_{\text{post}+5}$ and is strictly **PEAD-purged** so no training label extends into `2019` and no validation label extends into `2020`.
