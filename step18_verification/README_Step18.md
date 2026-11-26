# Step 18 — EARN earnings-data source-verification pilot

## EPS standard (proposed)
**Adjusted/non-GAAP diluted EPS as originally reported, before subsequent stock-split restatement.** Use one provider's contemporaneous pre-release consensus throughout any final experiment. The chosen provider for the first verification case is **FactSet**; it is *not* established for the other six cases.

## What we found
- Seven flagged Tesla events are indexed for document checking.
- Three events (2018-10-24, 2019-04-24 and 2019-10-23) have pre-announcement articles whose timing and estimate values were checked. Their estimates have not all been shown to use exactly the selected EPS standard.
- Strongest case: 2019-10-23 FactSet expected **−$0.46 adjusted EPS** in an October 22 preview; Tesla's SEC filing reports **+$1.86 non-GAAP diluted EPS**. The historical source supports pre-release availability and actual value, but the precise basic/diluted convention of FactSet's estimate is not explicit; **not yet strict-approved**. The original Kaggle estimate is −$0.42 and must not be overwritten.
- In particular, Tesla's *basic* non-GAAP EPS in Q3 2019 was **$1.91**, while *diluted* non-GAAP EPS was **$1.86**. This is a real accounting distinction, not noise.
- **Strict eligible training events: 0**. This is intentional; a single reviewed quarter would not suffice for model training anyway.

## Reliable source links
- 2019-10-22 FactSet estimate: https://www.teslarati.com/tesla-tsla-q3-2019-earnings-call-wall-st-expectations/
- Tesla Q3 2019 SEC financial report: https://www.sec.gov/Archives/edgar/data/1318605/000156459019037581/tsla-ex991_154.htm
- Tesla announced Q3 2019 results after the close: https://ir.tesla.com/press-release/tesla-announces-date-third-quarter-2019-financial-results-and
- 2018-10-24 pre-release expectations: https://electrek.co/2018/10/24/tesla-tsla-q3-2018-earnings-results-preview/
- Tesla Q3 2018 SEC actual non-GAAP diluted EPS: https://www.sec.gov/Archives/edgar/data/1318605/000156459018024902/tsla-ex991_6.htm
- 2019-04-24 pre-release expectations: https://electrek.co/2019/04/24/tesla-tsla-q1-earnings-preview/
- Tesla historical comparative figures: https://www.sec.gov/Archives/edgar/data/1318605/000156459020002489/tsla-ex991_340.htm

## Next action
Verify FactSet estimate's adjusted diluted convention (and historical original share basis), then validate a larger set of **one-provider** event records. A **single** event with documented sources can demonstrate feasibility but cannot establish statistical or forecasting performance. The original 140-row Kaggle data remains preliminary, unchanged.

## How to use
`python check_pilot.py` from this folder. The script keeps `strict_eligible_events.csv` empty until provenance and EPS basis fields satisfy all checks. Set fields TRUE only after genuine external verification.
