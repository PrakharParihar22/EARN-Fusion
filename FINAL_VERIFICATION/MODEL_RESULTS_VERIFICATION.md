# MODEL RESULTS & ARCHITECTURE VERIFICATION — EARN-Fusion 9-Way & Step 30 V2

**Verification Date:** 2026-12-06  
**Audited Code & Checkpoints:** `final_research/src/earn_fusion.py`, `final_research/experiments/03_train_and_evaluate_earn_fusion.py`, `final_research/models/*_seed42.pt` (8 checkpoints), `final_research/results/earn_fusion_{per_seed_results, summary_comparison, selective_curves, bigmover_test_predictions, gate_weights}.csv`, `outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv`.

---

## 1. Three-Branch Architecture Implementation Audit

| Module / Component | Code Evidence (`earn_fusion.py` & `03_...py`) | Verification Verdict |
|---|---|---|
| **Branch A (`BranchA_TextEncoder`)** | Input: normalized 768-d FinBERT CLS + `[pos, neg, neu, has_news]` (`4-d`) → `772 -> 128 -> 64` (GELU + LayerNorm + Dropout `0.30`). Masked to zero when `has_news == 0`. | **VERIFIED** |
| **Branch B (`BranchB_MarketLSTM`)** | Input: causal 20-day `(return_1d, excess_1d, hl_range, volume_ratio_20d)` seq `(B, 20, 4)` → 1-layer LSTM (`h=48`) + 12-d pre-event tabular proj (`32-d`) → `80 -> 64`. Zero future leak (`r_pre = -0.062` with `imm_return`). | **VERIFIED** |
| **Branch C (`BranchC_EARNModule`)** | Splits `x_exp` `(B, 7)` (6 PIT XBRL proxies + `cons_avail=0`), `x_rep` `(B, 3)` (zeroed pre-announcement via `rep_avail=0`), `x_ctx` `(B, 6)` (prior 4Q abs move/std, days since filing, news counts, masked session slot). Computes `delta_surp = (h_rep - h_exp) * rep_avail` and fuses `[h_exp, z_surp, z_hist] -> 64-d`. *(Nuance: in `7_Full_No_Expectation`, `X_exp`, `X_rep`, `rep_avail` are zeroed while `X_ctx` remains active.)* | **VERIFIED (WITH NUANCE)** |
| **Modality-Gated Fusion** | `gates = Softmax(Linear(concat_z))`, `z_fused = sum(g_k * z_k) + 0.5 * inter_net(concat_z)` for `fusion_mode="gated"`; flat MLP head for `fusion_mode="concat"`. Novelty claim must be qualified as empirical expectation-context separation + CF regularization over standard 2-branch baselines—not simply having 3 branches. | **VERIFIED** |
| **Training & Reproducibility** | AdamW (`lr=1e-3`, `wd=1e-3`), class-balanced `BCEWithLogitsLoss(pos_weight=neg/pos)`, CF loss weight `0.50` on covered train rows only, grad clip `1.0`, early stop patience `8` on **validation ROC-AUC**, seeds `42..46`. All 8 `seed42` `.pt` forward passes match `per_seed_results.csv` to **`0.00e+00` (`1.11e-16`)** AUC diff! | **VERIFIED** |

---

## 2. Independent Recalculation & Exact Model Attribution Audit

Checking `earn_fusion_per_seed_results.csv` vs `earn_fusion_summary_comparison.csv` across all 4 targets × 8 neural configurations yielded **`0` aggregation mismatches**. All test predictions in `earn_fusion_bigmover_test_predictions.csv` (`n=231`) match reported `ens_auc` & `ens_acc` to exact machine precision (`0.693358`, `0.688604`, `0.690642`).

### Critical Model-Attribution Table (`Immediate_BigMover_Volatility`, `n_test = 231`, 5-Seed `42–46`)

| Exact Model Name | Type / Gates | Acc (5-Seed Mean) | ROC-AUC (5-Seed Mean ± SD) | 5-Seed Ensemble AUC | ECE (5-Seed Mean) | Accurate Attribution Note |
|---|---|---|---|---|---|---|
| `1_Market_Only_Classical` | Logistic(`C=0.1`) on market tab | `64.50%` | `0.6743` (`1` run) | — | `0.0587` | Classical market-only baseline (`p < 0.001` vs `0.50`). |
| `2_FinBERT_Only` | Branch A only | `48.92%` | `0.4878 ± 0.0340` | `0.4951` | `0.1004` | Text alone fails (`p = 0.8795` vs `0.50`). |
| `3_Market_LSTM` | Branch B only | `63.20%` | `0.6876 ± 0.0111` | `0.6934` | `0.0727` | Strong non-text baseline (`p < 0.001` vs `0.50`). |
| `4_FinBERT_Plus_LSTM` | 2-branch Concat | `61.13%` | `0.6733 ± 0.0205` | `0.6886` | `0.0750` | Conventional FinBERT+LSTM baseline. |
| `5_EARN_Only` | Branch C only | `60.78%` | `0.6514 ± 0.0238` | `0.6564` | `0.0625` | Standalone PIT XBRL/historical expectation branch. |
| **`6_FinBERT_LSTM_EARN_Concat`** | **3-branch Concat (no gates)** | `63.55%` | **`0.7055 ± 0.0128`** | **`0.7133`** | `0.0658` | **Highest overall ROC-AUC (`0.7055`). Must NOT be attributed to gated Full models!** |
| `7_Full_No_Expectation` | 3-branch Gated (`X_exp=0`, `X_ctx` kept) | `63.29%` | `0.6857 ± 0.0122` | `0.6918` | `0.0529` | Ablation isolating `X_exp` from context+gates. |
| **`8_Full_No_CF_Consistency`** | **3-branch Gated (`cf=0.0`)** | `62.94%` | **`0.6865 ± 0.0160`** | **`0.6961`** | **`0.0451`** | **Best calibration (`ECE 0.0451`, ens `0.0270`) & top-15% selective Acc (`82.98%`, `n=47`, `0.8303` AUC).** |
| **`9_Full_With_CF_Consistency`** | **3-branch Gated (`cf=0.5`)** | `62.16%` | **`0.6830 ± 0.0198`** | **`0.6906`** | `0.0514` | Best counterfactual stability + `0.7948` AUC at top-15% (`77.59%`, `n=58`). |

> **Attribution Correction Required:** In `manuscript.tex` (Abstract line 36 & Conclusion line 270), wording currently attributes `0.7055` AUC generically to *"the three-branch fusion / EARN-Fusion module"*. Task 6 must distinguish explicitly between `6_FinBERT_LSTM_EARN_Concat` (`0.7055` mean / `0.7133` ensemble) and full gated `8_Full_No_CF_Consistency` (`0.6865` mean / `0.6961` ensemble) / `9_Full_With_CF_Consistency` (`0.6830` mean / `0.6906` ensemble).

---

## 3. Summary Across Directional & PEAD Targets (Keep Targets Separate)

- **`Immediate_Direction` (`n=231`, pre-announcement):** Best AUC is `1_Market_Only_Classical` (`0.5590`, `55.41%`) and `3_Market_LSTM` (`0.5576`, `56.80%`, `p = 0.1100`); `9_Full_With_CF` reaches `0.5382` (`54.89%`, `p = 0.4180`). **Directional prediction stays near random walk.**
- **`Immediate_Excess_Direction` (`n=231`, pre-announcement):** All models stay in `0.4651–0.5292` 5-seed AUC (`9_Full_With_CF`: `0.5278` mean / `0.5336` ens, `p = 0.3760`).
- **`PEAD_5d_Direction` (`n=231`, post-announcement, PEAD-purged):** Best AUC is `1_Market_Only_Classical` (`0.5561`, `p = 0.1440`) and `3_Market_LSTM` (`0.5432` mean / `0.5570` ens, `p = 0.1240`); `9_Full_With_CF` gives `0.5246` mean (`p = 0.4140`) while cutting ECE vs `8_Full_No_CF` (`0.1588 -> 0.0580`).
- **Step 30 V2 Scaled (`scaled_and_selective_accuracy_CLEAN_1TO1.csv`, frozen val thresholds):**
  - `News46` BigMover (`n_test=232`): `66.38%` (`0.728` AUC) @ `100%` → **`80.26%`** (`0.768` AUC, `0.606` MCC) @ `32.76%` realized (`n=76`, req `25%`).
  - `All364` BigMover (`n_test=1,911`): `64.52%` (`0.682` AUC) @ `100%` → **`77.19%`** (`0.740` AUC, `0.494` MCC) @ `14.91%` realized (`n=285`, req `15%`).
  - Both `Immediate_Direction` (`51.29%–52.12%` full) and `PEAD_5d_Direction` (`47.84%–52.38%` full) stay weak even at `14,372` events.
