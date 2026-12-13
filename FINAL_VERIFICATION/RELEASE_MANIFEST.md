# RELEASE MANIFEST — Shareable Research Footprint & Hygiene Check

**Verification Date:** 2026-12-06  

---

## 1. Security, Credential & Temporary-File Hygiene

| Check | Observation | Status |
|---|---|---|
| **Credentials / Secrets / API Keys** | Scanned workspace (excluding `research_env/`): `credential_named_files: []` (zero `.env`, API keys, tokens, or passwords). | **VERIFIED CLEAN** |
| **Compiled PDF Policy** | Confirmed `project_pdfs: []` (zero `.pdf` files stored in repository); `*.pdf` enforced in `.gitignore`. | **VERIFIED CLEAN** |
| **Temporary Caches / Legacy Removals** | `.gitignore` excludes `__pycache__/`, `*.py[cod]`, `.venv/`, `.vscode/`, multi-GB `*.zip`/`*.7z`/`*.json.xz`/raw CSVs, while explicitly whitelisting lightweight verified summary tables (`scaled_and_selective_accuracy_CLEAN_1TO1.csv`, `final_research/configs/*.json`, `final_research/results/*.csv`, `data_quality_audit_summary.json`). Legacy `final_research/web/`, `Financial-News-Semantic-Audit/{paper,figures}` cleanly removed. | **VERIFIED CLEAN** |

---

## 2. Exact Shareable Release Package (Usable on Another Laptop)

Without uploading the ~`5 GB` third-party raw archives (`EARN_FinData_Starter/data/`), the lightweight shareable release contains:

| Component | Exact Path(s) | Footprint | Can Be Redistributed? |
|---|---|---|---|
| **Core Source Modules** | `final_research/src/{data_utils,earn_fusion,metrics,live_inference}.py`, `final_research/configs/experiment_config.json` | `< 0.1 MB` | Yes (MIT License). |
| **Experiment & Audit Scripts** | `final_research/experiments/01..06*.py`, `EARN_FinData_Starter/step01..step30*.py`, `Financial-News-Semantic-Audit/experiments/01..45*.py`, `app.py`, `show_supervisor_results.py` | `< 0.9 MB` | Yes (MIT License). |
| **Verified Summary Results & Figures** | `final_research/results/{*.csv,*.json}` (incl. `sec_ex991_*`), `final_research/tables/*`, `final_research/figures/*.png`, `EARN_FinData_Starter/outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv`, Track 1 `results/` & `semantic_audit/` summary CSVs | `~10 MB` | Yes (aggregated empirical outputs & charts). |
| **Saved Checkpoints & Dataset NPZ** | `final_research/models/*.pt` (`4.72 MB`), `final_research/results/earn_fusion_dataset.npz` (`3.06 MB`), `final_research/results/sec_ex991_finbert_cache.npz` | `~12 MB` | Code weights redistributable; `.npz` caches contain derived FinBERT CLS vectors; `sec_ex991_texts.csv` holds public-domain SEC Form 8-K Exhibit 99.1 excerpts. |
| **Manuscript & Docs** | `final_research/paper/manuscript.tex`, `final_research/{README,REPRODUCIBILITY,LIMITATIONS,FINAL_RESEARCH_AUDIT}.md`, `FINAL_VERIFICATION/*.md`, `README.md`, `requirements*.txt` | `< 0.3 MB` | Yes. |
| **Excluded Raw Third-Party Datasets** | `EARN_FinData_Starter/data/{stock_prices_latest.csv, earnings_latest.csv, submissions.zip, companyfacts.zip, historical_news/*}`, `Financial-News-Semantic-Audit/data/` | `~5.05 GB` | **Do NOT bundle/redistribute** (`stock_prices_latest.csv`, `earnings_latest.csv`, historical news snippets subject to Kaggle/publisher source terms; SEC `submissions.zip`/`companyfacts.zip` available freely from SEC EDGAR bulk downloads). |

---

## 3. Clean Setup Steps on a Fresh Laptop

1. Clone repository and install dependencies: `pip install -r requirements-research.txt` (or `pip install -r requirements.txt` for lightweight Streamlit summary mode).
2. Run offline verification immediately using included summary metrics & tests:
   - `python -B -m unittest discover -s final_research/tests -v`
   - `python -B show_supervisor_results.py`
   - `python -B -m streamlit run app.py`
3. *(Optional full raw pipeline re-run)* Download raw Kaggle OHLCV/Earnings, historical news JSON archives, and SEC EDGAR bulk `submissions.zip` + `companyfacts.zip` into `EARN_FinData_Starter/data/`, pre-cache HuggingFace models (`ProsusAI/finbert`, `sentence-transformers/all-MiniLM-L6-v2`, `google/flan-t5-base`), and follow `final_research/REPRODUCIBILITY.md`.
