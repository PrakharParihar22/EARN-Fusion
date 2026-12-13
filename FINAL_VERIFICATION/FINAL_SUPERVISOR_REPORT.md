# FINAL SUPERVISOR REPORT — Independent Scientific Assessment of EARN-Fusion

**Report Date:** 2026-12-10  
**Project:** `EARN-Fusion: Expectation-Aware Financial Reasoning with Counterfactual Consistency for Stock Prediction`
**Final Release Checklist:** [`../FINAL_PDF_RELEASE_CHECK.md`](../FINAL_PDF_RELEASE_CHECK.md)

---

## ⚡ Easy 60-Second Executive Summary (Start Here)

**In 3 Sentences (Easy Talking Points):**
1. **Why we audited everything first:** `78%` of scraped stock news is not directly about the company and `65.45%` of free Kaggle EPS numbers do not match official SEC GAAP filings, so we built a leak-free benchmark over **`14,372` SEC Form 8-K Item 2.02 filings (`364` firms)**.
2. **Up/Down vs. Big Moves:** Predicting **Up vs. Down** stays near market efficiency (**`53%–57%`**, `p >= 0.11`), **whereas spotting Big Moves (`|return| > 2.66%`) works reliably vs. random chance** (**`0.7055` AUC** 3-branch concat; **`80.26%` accuracy** when keeping top-confidence picks across `364` firms).
3. **Stability & Honest Caveats:** Adding counterfactual rewording consistency cuts unnecessary prediction shifts by **`10.8×–29.2×`** and halves calibration error (`ECE`), though paired BigMover differences vs. market-only/text baselines are not significant (`p >= 0.55`) and pure paraphrase loss also dampens entity/polarity sensitivity.

| Question | Simple Answer | Verified Numbers | Honest Caveat |
|---|---|---|---|
| **Did raw news/Kaggle data have traps?** | Yes — major leaks fixed first | Only `21.98%` direct news; `34.55%` GAAP EPS match; `0.9789 -> 0.5576` leak fixed | No proprietary PIT IBES/FactSet consensus locally |
| **Can AI predict Up vs. Down?** | **No** (market is efficient) | `53.20%` Track 1 · `54.89%–56.80%` Track 2 (`p >= 0.11`) | Matches all 4 reproduced baselines (`48.4%–52.7%`) |
| **Can AI predict Big Moves (`>2.66%`)?** | **Yes** vs. chance | `0.7055` AUC concat · `0.6865` / `0.0451` ECE gated · **`80.26%`** News46 selective | Paired AUC vs. Market LSTM / FinBERT+LSTM `p >= 0.55` |
| **Does rewording stability work?** | **Yes** on paraphrases | `10.8×` (ImmDir) & `29.2×` (PEAD 5d) shift drop; PEAD ECE `0.1588 -> 0.0580` | Entity swaps & Bull/Bear polarity also compress |
| **Does solving news sparsity (`Ex 99.1`) unlock 5d drift?** | **Helps calibration, not AUC** | `1,753 / 1,773` (`98.87%`) SEC Exhibit 99.1; ECE `0.1588 -> 0.0759` | `PEAD_5d_Direction` stays `~51%` (`p >= 0.62`) without consensus |

---

## 1. Direct Evidence-Based Answers to All 12 Assessment Questions (Master Prompt Sec. 13)

1. **Does the EARN branch improve performance over the relevant ablation?**
   **Conditionally — modestly on calibration/excess direction, not on raw next-day return or BigMover overall AUC.** Comparing `8_Full_No_CF_Consistency` (`0.6865` BigMover AUC, `0.5046` ImmDir AUC, `0.5292` ImmExc AUC) vs `7_Full_No_Expectation` (`0.6857`, `0.4842`, `0.5067` — which zeroes `X_exp`/`X_rep` while leaving `X_ctx`), trailing SEC XBRL expectations yield a small non-significant lift (`p = 0.9165` on BigMover, `p = 0.1070` on ImmDir with `+CF`), with one unadjusted difference (`9_Full_With_CF` vs `7_No_Exp` on `Immediate_Excess_Direction`: `ΔAUC = +0.0813`, `p = 0.0350` raw across 20 tests).
2. **Does the full gated model outperform the simpler concatenation model?**
   **No on raw BigMover ROC-AUC (`0.6865` / `0.6830` gated vs `0.7055` for `6_FinBERT_LSTM_EARN_Concat`, `0.7133` ensemble); Yes on calibration (`ECE`) and selective precision.** Full gated `8_Full_No_CF_Consistency` achieves the lowest `Immediate_BigMover_Volatility` calibration error (`ECE = 0.0451` mean vs `0.0658` for `6_Concat`, and `0.0270` ensemble) and reaches `82.98%` (`n=47`, `0.830` AUC) at frozen top-15% confidence.
3. **Does the model improve immediate directional prediction?**
   **No.** `Immediate_Direction` (`n=231`) stays between `42.16%–56.80%` (`0.4585–0.5590` AUC, all `p >= 0.11` vs `0.50`). `3_Market_LSTM` (`56.80%`, `0.5576` AUC) and `1_Market_Only_Classical` (`55.41%`, `0.5590` AUC) tie or exceed full `EARN-Fusion` (`54.89%`, `0.5382` AUC, paired `p = 0.3170`).
4. **Does it improve BigMover/volatility prediction?**
   **Yes vs random chance (`p < 0.001`), NOT significantly vs market-only baselines in paired tests.** `6_FinBERT_LSTM_EARN_Concat` achieves `0.7055` AUC (`p < 0.001` vs `0.50`), and Step 30 V2 validation-calibrated scaling across 364 firms reaches `80.26%` (News46, `32.8%` actual cov) and `77.19%` (All364, `14.9%` actual cov). However, paired `ΔAUC` of gated `EARN-Fusion` over `3_Market_LSTM` (`0.6876`) or `4_FinBERT_Plus_LSTM` (`0.6733`) is NOT statistically significant (`p >= 0.55`).
5. **Does it improve PEAD prediction?**
   **No on directional AUC (`0.5246`, `p = 0.4140`), Yes on calibration.** `1_Market_Only_Classical` (`0.5561` AUC) outperforms `9_Full_With_CF` (`0.5246` AUC, paired `p = 0.6260`), while `+CF` regularization cuts PEAD `ECE` sharply from `0.1588` (`No CF`) to `0.0580`.
6. **Does counterfactual consistency reduce irrelevant paraphrase sensitivity?**
   **Yes, substantially.** Over `n = 73` covered test events, `+CF` (`lambda_CF = 0.50`) reduces paraphrase `|Δp|` by **`10.8×`** on `Immediate_Direction` (`0.0360 -> 0.0033`) and **`29.2×`** on `PEAD_5d_Direction` (`0.0908 -> 0.0031`), and reduces paraphrase flips (`5.48% -> 3.84%`, `13.70% -> 3.84%`).
7. **Does it preserve sensitivity to meaningful entity changes?**
   **No — excessive invariance occurs.** Single-token `EntitySwap` sensitivity drops `18.6×` (`0.0364 -> 0.0020`) on `Immediate_Direction` and `35.3×` (`0.0591 -> 0.0017`) on `PEAD_5d_Direction`. Our live extreme polarity stress test (`BullBeat` vs `BearMiss`) also shows sentiment sensitivity compressed on `Immediate_Direction` (`0.1409 -> 0.0159`) and `PEAD_5d` (`0.0456 -> 0.0100`).
8. **Are the results statistically significant?**
   - **Yes vs random chance (`0.50`)** for **all market/fusion BigMover volatility models (`p < 0.001`)**.
   - **No** for any model on `Immediate_Direction`, `Immediate_Excess_Direction`, or `PEAD_5d_Direction` vs `0.50` (`p >= 0.11`).
   - **No** for pairwise `EARN-Fusion` improvements over `Market_LSTM` / `FinBERT+LSTM` (`p = 0.24..0.93`). Only 1 of 20 paired tests (`Immediate_Excess_Direction`, `+CF` vs `No_Expectation`) has raw `p = 0.0350` (not significant after multiple-test adjustment).
9. **Which results are robust across seeds (`42–46`)?**
   - BigMover volatility predictability (`0.6514–0.7055` AUC across configs with low `auc_std = 0.011–0.024`).
   - Counterfactual paraphrase stabilization and PEAD calibration (`ECE` reduction) across all 5 seeds.
   - Null directional predictability (`~0.46–0.56` AUC across all 5 seeds & 4 reproduced literature models).
10. **What is the actual contribution of the proposed method?**
    Not a black-box directional price predictor, but an **end-to-end point-in-time auditing & expectation-aware multimodal framework**: (a) forensic removal of 4 severe leakage/provenance traps, (b) quarantining unverified Kaggle EPS (`34.55%` GAAP match) in favor of matched-period XBRL proxies, (c) clean modular 3-branch + counterfactual KL/L2 regularization improving calibration & magnitude ranking (`0.7055` concat / `0.6961` gated ensemble / `80.26%–82.98%` selective accuracy), and (d) honest empirical boundaries.
11. **What remains unproven because historical analyst consensus is unavailable?**
    Whether true point-in-time **IBES/FactSet/Zacks institutional consensus EPS & pre-announcement revisions** (which differ fundamentally from trailing seasonal accounting proxies `EPS_{q-4}`) unlock statistically significant directional forecasting above the `~52%–57%` efficiency band.
12. **What should be presented to the research supervisor?**
    1. Start with the **4 leakage/provenance failures caught and fixed** (`0.9789 -> 0.5576`, `34.55%` GAAP match, `21.98%` direct news, 1-to-1 Item `2.02` `14,372` events / `364` firms).
    2. Present the **clean directional null finding (`52%–57%`, `p >= 0.11`) vs. verified volatility-jump predictability (`0.7055` concat / `0.6961` gated ens / `80.26%–82.98%` validation-frozen selective accuracy)**.
    3. Present the **counterfactual stability vs. excessive-invariance trade-off** honestly as motivation for future entity-contrastive penalties.
    4. Use the updated unified Streamlit Studio (`streamlit run app.py`) and updated `show_supervisor_results.py` for the live demo.

---

## 2. Explicit Separation of Contributions, Weak Results & Limitations

- **Demonstrated Findings:** Data-provenance/leakage elimination across Track 1 (`4,686`) and Track 2 (`1,773` across `42` active firms / `14,372` across `364` firms); statistically significant `Immediate_BigMover_Volatility` predictability (`p < 0.001` vs chance) & validation-calibrated selective abstention (`80.26%` News46, `77.19%` All364, `82.98%` neural ensemble); `10.8×–29.2×` paraphrase stabilization and improved calibration (`ECE`).
- **Weak / Inconclusive Findings:** Daily & earnings directional return prediction (`Immediate_Direction`, `Immediate_Excess_Direction`, purged `PEAD_5d_Direction`) stays near random-walk efficiency; gated `EARN-Fusion` does not beat `Market_LSTM`/`FinBERT+LSTM` in pairwise ROC-AUC (`p >= 0.55`).
- **Engineering Contributions:** Modular PyTorch 3-branch + counterfactual pipeline (`final_research/src/`), automated zero-leakage test suite (`11/11` passing), 1-to-1 Item `2.02` + matched-period XBRL extractor (`step30_validation_calibrated_v2.py`), and consolidated interactive Streamlit studio (`app.py`).
- **Methodological Contributions:** Formal separation of verified PIT vs derived accounting proxies vs unavailable consensus (`cons_avail = 0`), pre vs post announcement execution modes, validation-frozen selective curves, and paired counterfactual sensitivity + excessive-invariance diagnostics.
- **Remaining Limitations:** (1) No proprietary IBES/FactSet PIT consensus feed; (2) calendar-day granularity on bulk SEC XBRL `filed` stamps—all pre-announcement & Step 30 V2 models strictly enforce `filed_date < filing_date` (`0` same-day facts), whereas the preserved `EARN`-enabled `PEAD_5d_Direction` runs (`filed_date <= react_close_date`) included `93` same-day `>= 16:00 ET` updates (`62` train, `17` val, `14` test) alongside `303` `< 16:00 ET` updates (kept untouched per no-retrain policy; `1–4` and `7` do not use `X_rep`); (3) sparse pre-filing historical news (`227` covered events carrying `96` event-level `DIRECT` flags across `95` unique headlines); (4) frozen CPU FinBERT embeddings; (5) excessive invariance under pure paraphrase KL loss; (6) local LaTeX compiler absent (compiled PDF refreshed externally via Overleaf).
- **Future Research:** Integrate licensed IBES/FactSet timestamps into Branch C's `cons_avail` slot and pair paraphrase consistency with contrastive entity/sentiment margin losses.

---

## 3. Comparison With 3 Accuracy-Comparable Research Papers (Accuracy, Efficiency, Drawbacks & Novelty)

| Dimension | **Noseda et al. (ETH Zürich, May 2026)** | **HAN — Hu et al. (WSDM 2018)** | **Chen et al. (2024)** *(FinBERT + LSTM)* | **EARN-Fusion (Ours)** |
|---|---|---|---|---|
| **Accuracy** | **In PDF (`Table 1, p. 4`, `152` test EA):** **`44.08%`** Acc / `0.325` Macro-F1 (**LSTM**) & **`43.42%`** Acc / **`0.390`** Macro-F1 (**Attention**) with FinBERT *(3-class `UP/DOWN/NEUTRAL`; `38.82%`/`39.47%` without)* | **In PDF:** **`47.8%`** (`0.478`, `HAN-SPL`, 3-class `Up/Down/Stable`)<br>**On our clean local runs (5-seed):** **`48.43%`** (`0.493` AUC, Track 1) & **`52.21%`** (`0.506` AUC, Track 2) | **In PDF (`Table 7, p. 12`):** **`0.4900`** (downtrend) & **`0.4742`** (uptrend) avg F1; per-stock Recall/Acc (`pp. 9–11, 31–32`) ≈ **`45%–55%`**<br>**On our clean local runs (5-seed):** **`52.47%`** (`0.536` AUC, Track 1) & **`48.84%`** (`0.516` AUC, Track 2) | **Up/Down (`Track 2 +CF`):** **`54.89%`** (`0.538` AUC, beats reproduced baselines on T2 while honest about `p >= 0.11`)<br>**Big Move (`>2.66%`):** **`63.55%`** full / **`0.7055` AUC** (`6_Concat`, `p < 0.001`), **`80.26%`–`82.98%`** selective Acc<br>**Calibration:** **`0.0451` ECE** (`BigMover`), **`0.0580` / `0.0759` ECE** (`PEAD`) |
| **Efficiency** | Compact `21`-dim multimodal inputs (`15` FactSet + `3` tech + `3` FinBERT probs) over `T=30` days with 2-layer LSTM/Transformer | Fast hierarchical word/sentence/temporal attention + Self-Paced Learning (`SPL`) over daily news (no heavy LLM) | Sliding-window Keras-tuned stacked LSTM (`2–8` layers, `100–500` units) + fine-tuned FinBERT on daily OHLCV/TA + EODHD Yahoo news (`12` stocks) | **Fast CPU-ready design (`torch+cpu`):** cached FinBERT + `flan-t5` + compact `d=64` 3-branch gated model; offline selective scaling to **`14,372` events / `364` firms** |
| **Drawbacks** | Small 10-month `FactSet` sample (`152` test events); `tau=3%` mixes magnitude (`~67%` neutral) with direction; no SEC 8-K timestamp/GAAP audit, no calibration or CF check | Text-only news focus (zero price/accounting surprise branch); mixes 3-class stability with direction; no SEC 8-K timestamp/GAAP audit, calibration (`ECE`), or CF check | Original 12-stock split had `85` duplicate headlines; sliding window requires daily FinBERT re-tuning; no accounting branch, no SEC audit, no CF/calibration checks | No paid `IBES`/`FactSet` consensus (`cons_avail=0`); gated BigMover AUC ties `Market_LSTM` (`p >= 0.55`); `+CF` over-flattens `EntitySwap` (`0.0020`) & polarity; preserved EARN PEAD runs include `93` same-day `>=16:00 ET` filings |
| **Novelty** | Pre-announcement FinBERT sentiment + `15` FactSet fundamentals + 30-day prices on earnings days with asymmetric error cost | Hierarchical attention over news corpus + Self-Paced Learning (`SPL`) curriculum to filter noisy financial articles | FinBERT representative-headline selection + fine-tuned FinBERT/LSTM fusion on daily news and prices | **4-in-1:** (1) Forensic leak/SEC 8-K audit (`14,372` filings) + `98.87%` Ex 99.1 check; (2) Pre/Post `EARN` XBRL surprise branch + softmax gate; (3) Predictable **Big Move** (`364` firms, frozen selective tiers) vs. directional null boundary; (4) `10.8×–29.2×` CF stability + honest invariance diagnosis |

*(Additional literature context in `manuscript.tex`: **CAMEF — Zhang et al. (KDD 2025)** targets 5-min continuous macro-index regression using `MSE/MAE` (`-62.55%` avg MSE vs. `iTransformer`; no `% Accuracy`, corporate news left for future work, Sec 7 p. 9). Local binary runs in `44` & `step28` also cover `StockNet` [`58.23%` published on tweets -> **`51.02% / 51.76%`** locally] and `MAN-SF` [`~60.5%–60.8%` published on tweets -> **`51.57% / 52.73%`** locally].)*
