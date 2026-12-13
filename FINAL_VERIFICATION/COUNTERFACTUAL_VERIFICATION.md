# COUNTERFACTUAL VERIFICATION — Semantic Stability & Excessive-Invariance Audit

**Verification Date:** 2026-12-06  
**Audited Code & Artifacts:** Track 1 `Exp 32–42` (`matched_paraphrase_controls.csv`, `distance_matched_semantic_results.csv`, `multibackbone_counterfactual_robustness.csv`), Track 2 `02_build_track2_counterfactuals_and_dataset.py`, `03_train_and_evaluate_earn_fusion.py`, `track2_counterfactual_pairs.csv` (`n=227`), `earn_fusion_counterfactual_consistency.csv`, plus live seed-42 `.pt` + `ProsusAI/finbert` polarity probe.

---

## 1. Track 1 Preserved Audit Verification (`Exp 32, 33, 40, 42`)

- `Exp 32` (`32_clause_level_semantic_filter.py`) and `Exp 33` (`33_generate_matched_paraphrases.py`) outputs remain intact on disk (`matched_paraphrase_controls.csv` `671` rows, `n=78` paired controls; distance calipers `<= 0.02`: Entity `0.0375` vs. Para `0.0582`, `p = 0.0168`; `<= 0.05`: Entity `0.0359` vs. Para `0.0656`, `p = 0.0024`).
- Multi-backbone (`Exp 42`): FinBERT (`p = 0.6027`), DistilBERT (`p = 0.7413`), and MiniLM (`p < 0.001`) confirm unregularized encoders shift as much or more on meaning-preserving paraphrases than on entity swaps.

---

## 2. Track 2 Counterfactual Pair Construction & Ratios Verified (`n = 227` Pairs, `n = 73` Test)

- `track2_counterfactual_pairs.csv`: **`227` strictly pre-filing pairs** (`train=82`, `validation=72`, `test=73`). `google/flan-t5-base` paraphrases achieve mean MiniLM cosine similarity **`0.9222`** (median `0.9336`, min `0.5319`; note Track 2 retains all `227` covered pairs without a hard `>= 0.86` threshold cutoff) and mean lexical edit distance **`0.1611`**.
- **Exact Ratio Verification (`8_Full_No_CF_Consistency` vs. `9_Full_With_CF_Consistency`, 5-seed mean on `n = 73` covered test events):**

| Target | `No-CF` Para `\|Δp\|` | `+CF` Para `\|Δp\|` | Para Reduction | `No-CF` Ent `\|Δp\|` | `+CF` Ent `\|Δp\|` | Ent Reduction | Para Flip Change |
|---|---|---|---|---|---|---|---|
| `Immediate_Direction` | `0.0360` | `0.0033` | **`10.76×` (`10.8×`)** | `0.0364` | `0.0020` | `18.56×` | `5.48% -> 3.84%` |
| `Immediate_Excess_Direction` | `0.0124` | `0.0036` | `3.48×` | `0.0115` | `0.0024` | `4.90×` | `6.58% -> 3.01%` |
| `Immediate_BigMover_Volatility` | `0.0111` | `0.0056` | `1.98×` | `0.0059` | `0.0029` | `2.05×` | `4.38% -> 3.84%` |
| `PEAD_5d_Direction` | `0.0908` | `0.0031` | **`29.18×` (`29.2×`)** | `0.0591` | `0.0017` | `35.27×` | `13.70% -> 3.84%` |

*(Ratio verification: `10.8×` holds ONLY for `Immediate_Direction` and `29.2×` holds ONLY for `PEAD_5d_Direction`; `Immediate_Excess_Direction` is `3.48×` and `Immediate_BigMover_Volatility` is `1.98×`.)*

---

## 3. Excessive-Invariance Scientific Probe (Does `+CF` Over-Suppress Meaningful Text Changes?)

Running direct per-event inference on the saved `seed42` checkpoints across all `n = 73` covered test events—adding an explicit **financial-polarity stress test** comparing a strong bullish headline (`ProsusAI/finbert` Pos=`0.9532`) vs. a strong bearish headline (`Neg=0.9731`) on identical market/XBRL inputs—reveals:

| Target (`seed42`, `n=73`) | Variant | Para `\|Δp\|` (Mean / Med) | Entity `\|Δp\|` (Mean / Med) | Bull vs. Bear Polarity `\|Δp\|` (Mean / Med, Flip %) | ZeroNews `\|Δp\|` |
|---|---|---|---|---|---|
| `Immediate_Direction` | `8_Full_No_CF` | `0.0765 / 0.0171` | `0.0951 / 0.0185` | `0.1409 / 0.1132` (`27.4%`) | `0.3504` |
| `Immediate_Direction` | `9_Full_With_CF` | `0.0044 / 0.0027` | `0.0024 / 0.0014` | **`0.0159 / 0.0156`** (`31.5%`) | `0.0972` |
| `Immediate_Excess_Direction` | `8_Full_No_CF` | `0.0034 / 0.0017` | `0.0025 / 0.0011` | `0.0123 / 0.0105` (`19.2%`) | `0.0171` |
| `Immediate_Excess_Direction` | `9_Full_With_CF` | `0.0034 / 0.0012` | `0.0019 / 0.0010` | `0.0329 / 0.0284` (`20.5%`) | `0.0987` |
| `Immediate_BigMover_Volatility` | `8_Full_No_CF` | `0.0099 / 0.0059` | `0.0054 / 0.0033` | `0.0601 / 0.0581` (`20.5%`) | `0.0366` |
| `Immediate_BigMover_Volatility` | `9_Full_With_CF` | `0.0043 / 0.0018` | `0.0018 / 0.0007` | `0.0425 / 0.0395` (`21.9%`) | `0.0725` |
| `PEAD_5d_Direction` | `8_Full_No_CF` | `0.0118 / 0.0052` | `0.0051 / 0.0020` | `0.0456 / 0.0443` (`20.5%`) | `0.0551` |
| `PEAD_5d_Direction` | `9_Full_With_CF` | `0.0021 / 0.0014` | `0.0011 / 0.0006` | **`0.0100 / 0.0089`** (`6.8%`) | `0.0327` |

### Honest Scientific Verdict
1. **Verified benefit:** Counterfactual KL/L2 consistency (`lambda_CF = 0.50`) eliminates spurious paraphrase instability **10.8×–29.2×** on `Immediate_Direction` and `PEAD_5d_Direction` and cuts out-of-sample `PEAD` calibration ECE (`0.1588 -> 0.0580`).
2. **Confirmed excessive-invariance side effect:** Because `L_CF` penalizes output shifts under paraphrases *without* a counterbalancing contrastive term on entity-swapped or sentiment-reversed text, it **simultaneously suppresses single-token `EntitySwap` sensitivity (`18.6×–35.3×`, down to `0.0017–0.0020`) AND heavily dampens financial-polarity sensitivity** on `Immediate_Direction` (`0.1409 -> 0.0159`) and `PEAD_5d_Direction` (`0.0456 -> 0.0100`), though nonzero `ZeroNews` (`0.033–0.099`) and `BigMover` polarity shifts (`0.0425`, `21.9%` flip) show Branch A is dampened rather than completely ignored. Thus, paraphrase consistency reduces lexical variance + improves calibration, **not** proven true causal semantic disentanglement.
