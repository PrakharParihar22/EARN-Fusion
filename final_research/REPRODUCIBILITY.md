# REPRODUCIBILITY & WINDOWS POWERSHELL EXECUTION GUIDE

All commands below assume the working directory is the repository root (`EARN_Fusion_Research\`) on Windows PowerShell 5.1+.

## 1. Environment Setup (Windows PowerShell)

```powershell
# Optional: create & activate a dedicated virtual environment
python -m venv .venv_earn_fusion
.\.venv_earn_fusion\Scripts\Activate.ps1

# Install exact dependencies
python -m pip install --upgrade pip
pip install -r .\final_research\requirements.txt
```

Verify core libraries and CPU/GPU status:

```powershell
python -c "import torch, sklearn, transformers, scipy, matplotlib; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'sklearn:', sklearn.__version__, 'transformers:', transformers.__version__)"
```

## 2. Syntax & Leakage Unit Tests

```powershell
python -m py_compile `
  .\EARN_FinData_Starter\step30_validation_calibrated_v2.py `
  .\final_research\src\data_utils.py `
  .\final_research\src\earn_fusion.py `
  .\final_research\src\metrics.py `
  .\final_research\src\live_inference.py `
  .\final_research\experiments\01_verify_data_and_quality.py `
  .\final_research\experiments\02_build_track2_counterfactuals_and_dataset.py `
  .\final_research\experiments\03_train_and_evaluate_earn_fusion.py `
  .\final_research\experiments\04_generate_figures_and_tables.py `
  .\final_research\experiments\05_fetch_sec_exhibit991.py `
  .\final_research\experiments\06_eval_ex991_pead.py

python -m unittest discover -s .\final_research\tests -v
```

## 3. Preserved Baseline Pipelines (Do NOT Overwrite Historical Outputs)

Track 1 (`Financial-News-Semantic-Audit/experiments/01–45`, including Experiments `32` and `33`) and Track 2 (`EARN_FinData_Starter/step01–step30`) results are already computed and preserved under `Financial-News-Semantic-Audit/results/`, `Financial-News-Semantic-Audit/semantic_audit/`, and `EARN_FinData_Starter/outputs/`.

## 4. Validated Step 30 & Audited EARN-Fusion Execution Order

```powershell
# A. Step 30 V2 1-to-1 Item 2.02 validation-calibrated run (preserves original scaled_and_selective_accuracy.csv)
python .\EARN_FinData_Starter\step30_validation_calibrated_v2.py

# B. Data quality & expectation variable audit (Sections 5-6)
python .\final_research\experiments\01_verify_data_and_quality.py

# C. Build audited 1-to-1 Item 2.02 + matched-period XBRL + Track 2 paraphrase/entity dataset (cached HuggingFace models)
python .\final_research\experiments\02_build_track2_counterfactuals_and_dataset.py

# D. Train and evaluate all 9 comparisons across 5 seeds (42..46) & pre/post announcement targets
python .\final_research\experiments\03_train_and_evaluate_earn_fusion.py

# E. Generate publication figures & verified LaTeX/CSV tables
python .\final_research\experiments\04_generate_figures_and_tables.py

# F. Fetch official SEC Form 8-K Exhibit 99.1 press releases (98.87% / 1,753 events) & run PEAD Bottleneck 2 ablation
python .\final_research\experiments\05_fetch_sec_exhibit991.py
python .\final_research\experiments\06_eval_ex991_pead.py
```

## 5. Headline Results & Interactive Inspection

```powershell
python .\show_supervisor_results.py
python -m streamlit run .\app.py
```
