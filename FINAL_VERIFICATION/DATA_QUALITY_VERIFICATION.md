# DATA QUALITY & EXPECTATION VARIABLE VERIFICATION

**Verification Date:** 2026-12-06  
**Machine-Readable Artifacts Audited:** `final_research/results/data_quality_audit_summary.json`, `dq_earnings_quality_report.csv`, `dq_stock_market_quality_report.csv`, `dq_news_*.csv`, `expectation_variable_classification.csv`, `earn_fusion_events_table.csv`.

---

## 1. Independent Data Quality Verification

| Source Dataset | Verified Scale | Key Quality Findings (Verified on Disk) | Remaining Issues |
|---|---|---|---|
| **Kaggle Earnings (`earnings_latest.csv`)** | `168,603` rows, `5,569` symbols (`2009-04-16` to `2021-06-14`) | `0` duplicate `(symbol, date)`, `119` invalid symbol strings, `32,387` missing `actual_eps`, `57,256` missing `eps_est`, `60,203` missing `release_time` (`16,191 / 22,488 = 72.00%` missing post-2019). Matches SEC GAAP Diluted EPS within `$0.02` on only **`34.55%` (`415 / 1,201`)** paired rows. | Both `kaggle_eps_est` and `kaggle_actual_eps` are strictly **quarantined** (`expectation_variable_classification.csv`). |
| **Kaggle Stock Prices (`stock_prices_latest.csv`)** | `232,819` clean rows (`47` firms, `1998-01-02` to `2021-06-11`) | `0` duplicate `(symbol, date)`, `0` non-positive closes, `40` zero-volume rows, `37` split events, `18` returns `>50%` (screened at `|ret_imm| <= 0.35` in event table). `0` non-finite market sequences. | None critical after screening. |
| **Historical News (`2017–2020_processed.json.xz`)** | `4,253` raw articles, `5,823` ticker matches (`47` companies) | `0` duplicate `(sym, date, title)`, `0` missing dates. Only **`1,280` (`21.98%`) `DIRECT`**, `1,129` (`19.39%`) `INDIRECT`, `1,372` (`23.56%`) `UNCERTAIN`, `2,042` (`35.07%`) `IRRELEVANT`. | High pre-filing sparsity: only `227` / `1,773` Item `2.02` events (`12.8%`) have pre-filing news (`82` train, `72` val, `73` test). |
| **Consolidated Tensor Table (`earn_fusion_events_table.csv`)** | `1,773` rows × `46` cols (`42` symbols) | **`0` duplicate `(sym, filing_date)`**, **`0` `Inf` values**. Structured missingness only in early-firm PIT XBRL warmup (`pit_eps_last`: `113`, `srw`: `123`, `sue_4q`: `300`, `rev_growth`: `284`, `net_margin`: `188`, `days_since_filing`: `54`, `hist_4q_abs_move`: `42`, `hist_4q_abs_std`: `84`), imputed via train medians in `train_only_impute_and_scale()`. | **`rep_is_direct == True` is `96` events (`31` test)** — NOT `111` as misstated in `manuscript.tex` line 110! Flagged for Task 6 correction. |

---

## 2. Expectation Feature Taxonomy & Conservative SEC Rules Verified

Checking `expectation_variable_classification.csv`, `data_utils.py`, and `03_train_and_evaluate_earn_fusion.py`:
- **Never labeled as analyst consensus:** `pit_eps_expected_srw` is strictly `EPS_{q-4}` (seasonal random-walk proxy from prior year same-quarter `10-Q`/`10-K` `filed_date < cutoff_date`). The dedicated institutional consensus availability bit (`cons_avail`) is hardcoded `0.0` (`03_train_and_evaluate...py:254`).
- **`pit_net_margin` period matching:** `data_utils.py:94-112` enforces an inner join on exact `period_end` between `NetIncomeLoss` and `Revenues`, both filtered `filed_date < cutoff_date`.
- **Date-only filing conservatism:** Because XBRL `filed` timestamps lack intraday hours, `filed_date < filing_date` guarantees zero same-day release leakage even for `pre`-market events.
- **Post-announcement `post_xbrl_surprise`:** Computed ONLY in post-announcement PEAD mode (`x_rep[:, 2]`) from `post_xbrl_eps - pit_eps_expected_srw` (`0.0` filled if unavailable; `post_xbrl_avail == 1` on `396` / `1,773` events).
