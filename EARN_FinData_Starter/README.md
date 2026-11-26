# EARN-FinData — Stage 1 Dataset Feasibility

This is a working starter, **not** a completed verified research dataset.

## Data to obtain
1. Kaggle: https://www.kaggle.com/datasets/tsaustin/us-historical-stock-prices-with-earnings-data
   - Extract `earnings_latest.csv` and `stock_prices.csv` (possibly inside its `stocks_latest` folder).
2. Future textual source: https://www.kaggle.com/datasets/tpotterer/motley-fool-scraped-earnings-call-transcripts

## Installation and execution
```bash
pip install pandas numpy
python prepare_earn_data.py --earnings data/earnings_latest.csv --prices data/stock_prices.csv --symbols AAPL,NVDA,NFLX,TSLA --out outputs
```
The script accepts common alternative column spellings and gives a clear error if the CSV layout differs.

## What it calculates
- Actual EPS minus estimated EPS
- Scaled earnings surprise (exploratory: difference/(abs(estimate)+0.01))
- First trading-session close **strictly after** the reported earnings date
- Next session close, return, and UP/DOWN label

## Critical research limitations
- Kaggle's historical estimates are **not verified point-in-time**. The file may reflect retrospectively compiled or revised consensus.
- The earnings CSV may not contain a verified release **time**. This script deliberately does not use release-day closes as target entry.
- The market return label measures the interval between two *post-report* closes, **not** the immediate announcement reaction; this choice must be justified for final experiments.
- No transcript/headline is automatically aligned; finBERT features are **not** fabricated.
- Prices may have survivorship bias, missing symbols or adjusted-price conventions.
- A true pre-event market lookback and explicit prediction timestamp must be built before training.
- Kaggle dataset license is listed as unknown; check reuse/redistribution conditions.
- `research_ready=False` for every row intentionally. These rows must not be represented as final publication-grade data.
- This code uses no synthetic metrics or invented observations.

## Next checkpoints
1. Inspect first 10 matched rows + missingness.
2. Verify pre-announcement estimates for a representative sample against timestamped archives.
3. Verify release time and whether transcripts were available at the prediction timestamp.
4. Decide event-prediction horizon and price adjustments.
5. Build pre-event market lookback only from preceding price sessions.
6. Deduplicate stocks/events and split chronologically before model fitting.
