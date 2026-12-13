# Financial News Semantic Audit (`Track 1`)

Daily stock-news semantic, structural, and counterfactual audit across `4,686` leakage-cleaned observations (`12` U.S. equities, `2021–2022`).

## Directory Layout

- `experiments/01`–`45`: End-to-end reproducible experiment scripts:
  - `01`–`15`: Data indexing, cross-split headline leakage removal (`4,771` → `4,686`), LSTM & deep multimodal fusion baselines.
  - `16`–`23`: Full-dataset & per-stock diagnostics, representation comparisons, rolling temporal cross-validation, and bootstrap significance tests.
  - `24`–`41`: Structural ablations (`n = 2,287`) and paired counterfactual `EntitySwap` vs. `Paraphrase` controls (`n = 78`) with representation-distance caliper matching (including preserved `Exp 32` & `33`).
  - `42_multibackbone_multiseed_robustness.py`: 5-seed balanced `DeepFusionModel` check + multi-backbone rolling CV and counterfactual robustness (`FinBERT`, `DistilBERT`, `MiniLM`).
  - `44_published_baselines_comparison.py`: 5-seed head-to-head reproduction of Chen et al. (2024), StockNet (2018), MAN-SF (2020), and HAN (2018), plus same-day target leakage diagnostic.
  - `45_finetune_finbert_top2.py`: End-to-end top-2-layer FinBERT fine-tuning ablation.
- `src/models/`: PyTorch model definitions (`lstm_baseline.py`, `deep_fusion.py`).
- `results/`: Summary metrics and out-of-sample test predictions.
- `semantic_audit/`: Counterfactual and structural perturbation outputs.
- *(Note: Legacy Track 1 `paper/` and `figures/` folders were retired after consolidating into `final_research/paper/` and `final_research/figures/`.)*

## Quick Run

```bash
python Financial-News-Semantic-Audit/experiments/42_multibackbone_multiseed_robustness.py
python Financial-News-Semantic-Audit/experiments/44_published_baselines_comparison.py
```
