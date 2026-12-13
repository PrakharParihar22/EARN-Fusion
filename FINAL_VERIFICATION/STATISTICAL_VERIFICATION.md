# STATISTICAL VERIFICATION — Bootstrap Methodology, Paired Tests & Significance Audit

**Verification Date:** 2026-12-06  
**Audited Code & Files:** `final_research/src/metrics.py`, `03_train_and_evaluate_earn_fusion.py`, `final_research/results/earn_fusion_summary_comparison.csv`, `earn_fusion_paired_tests.csv`, Track 1 `rolling_bootstrap_significance.csv` & `distance_matched_semantic_results.csv`.

---

## 1. Bootstrap Implementation & Sampling Unit Audit

| Metric / Script | Sampling Unit & Method | Multiple-Comparison Adjustment | Independent Verification |
|---|---|---|---|
| **Track 2 Single-Model AUC vs. `0.50`** (`03_train_and_evaluate...py:418`, `metrics.py:79-126`) | Event-level IID bootstrap (`n_boot = 2,000`, `seed = 42`, `clusters = None`) over `ens_te` (`n = 231`). Two-sided centered $p$-value clamped with `format_p_value` (`< 0.001` floor, never `0.0000`). | None applied (`4 targets × 9 models = 36` checks). Note: exact matches between recalculated `CI` and `earn_fusion_summary_comparison.csv` verified (`0` discrepancies). | **VERIFIED** *(Must state `event-level` vs. Track 1 `date-cluster`)* |
| **Track 2 Paired ΔAUC Tests** (`03_train_and_evaluate...py:456-464`, `metrics.py:129-162`) | Two-sided IID paired bootstrap (`n_boot = 2,000`, `seed = 42`, `n = 231`) comparing ensemble test probabilities (`model_a` vs. `model_b`). | **None applied** (`20` paired tests in `earn_fusion_paired_tests.csv`). | **VERIFIED** *(Raw unadjusted $p$-values)* |
| **Track 1 Rolling & Counterfactual Bootstraps** (`Exp 23, 40, 42`) | Date-cluster bootstrap (`3,000–5,000` draws). Note Track 1 CSV `multibackbone_counterfactual_robustness.csv` has raw `p = 0.0000` for MiniLM (`n_boot=3000`); `manuscript.tex` already reports `< 0.001` properly. | Documented by caliper (`<=0.02`, `<=0.05`). | **VERIFIED** |

---

## 2. Exact Paired Model Comparison Findings (`earn_fusion_paired_tests.csv`)

Checking **every single one of the 20 paired AUC comparisons** across all 4 targets (`9_Full_With_CF`, `8_Full_No_CF` vs `4_FinBERT+LSTM`, `3_Market_LSTM`, `7_Full_No_Expectation`, `1_Market_Only_Classical`):

1. **`Immediate_BigMover_Volatility` (ALL 5 paired tests are NOT statistically significant):**
   - `9_Full_With_CF` vs `4_FinBERT_Plus_LSTM`: `ΔAUC = +0.0020`, `95% CI [-0.0431, +0.0486]`, **`p = 0.9300`**.
   - `8_Full_No_CF` vs `4_FinBERT_Plus_LSTM`: `ΔAUC = +0.0075`, `95% CI [-0.0338, +0.0504]`, **`p = 0.7125`**.
   - `9_Full_With_CF` vs `3_Market_LSTM`: `ΔAUC = -0.0027`, `95% CI [-0.0507, +0.0437]`, **`p = 0.8975`**.
   - `9_Full_With_CF` vs `7_Full_No_Expectation`: `ΔAUC = -0.0011`, `95% CI [-0.0240, +0.0217]`, **`p = 0.9165`**.
   - `9_Full_With_CF` vs `1_Market_Only_Classical`: `ΔAUC = +0.0164`, `95% CI [-0.0368, +0.0694]`, **`p = 0.5455`**.
   - **Scientific Implication:** The `< 0.001` $p$-value proves `Immediate_BigMover_Volatility` predictability **beats a `0.50` coin flip**, NOT that gated `EARN-Fusion` beats `Market_LSTM` or `FinBERT+LSTM` in overall ROC-AUC!

2. **`Immediate_Direction` (ALL 5 paired tests NOT significant, `p = 0.1070..0.8675`)** and **`PEAD_5d_Direction` (ALL 5 paired tests NOT significant, `p = 0.2435..0.6260`)**.

3. **`Immediate_Excess_Direction` (1 of 20 unadjusted `p < 0.05`):**
   - `9_Full_With_CF_Consistency` vs `7_Full_No_Expectation`: `ΔAUC = +0.0813`, `95% CI [0.0054, 0.1544]`, **`p = 0.0350`** (raw unadjusted; would NOT survive Bonferroni correction across 20 tests `alpha = 0.0025`, and `9_Full_With_CF` vs `0.50` itself is `p = 0.3760`).

> **Mandatory Manuscript / Reporting Qualification:** Any claim about `EARN-Fusion` performance must explicitly separate `p < 0.001` vs. chance (`0.50`) on BigMover volatility from paired comparisons vs. `Market_LSTM`/`FinBERT+LSTM` (`p >= 0.55`), and disclose that `p = 0.0350` on `Immediate_Excess_Direction` vs. `No_Expectation` is unadjusted.
