#!/usr/bin/env python3
"""Prepare an exploratory, leakage-aware earnings-event dataset.
Does NOT certify point-in-time estimates or announcement times.
Usage: python prepare_earn_data.py --earnings earnings_latest.csv --prices stock_prices.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ALIASES = {
 "symbol":["symbol","ticker","stock_symbol"],
 "event_date":["date","earnings_date","reporteddate","report_date","announcement_date"],
 "actual_eps": [
    "eps",
    "reported_eps",
    "reportedeps",
    "actual_eps",
    "actualeps",
    "reported"
 ],
 "expected_eps": [
    "eps_est",
    "estimated_eps",
    "estimatedeps",
    "eps_estimate",
    "expected_eps",
    "estimate",
    "consensus_eps"
 ],
 "price_date":["date","price_date","timestamp"],
 "close":["adjusted_close","adjustedclose","adj_close","close"]
}
def norm(s): return str(s).strip().lower().replace(" ","_").replace("-","_")
def rename(df, mapping, required):
    columns={norm(c):c for c in df.columns}
    rename_map={}
    for target in required:
        found=next((columns[norm(alias)] for alias in mapping[target] if norm(alias) in columns),None)
        if found is None:
            raise ValueError(f"Missing {target}. Available columns: {list(df.columns)}")
        rename_map[found]=target
    return df.rename(columns=rename_map)

def run(earnings_path, prices_path, out_dir, symbols):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    e=rename(pd.read_csv(earnings_path,low_memory=False),ALIASES,["symbol","event_date","actual_eps","expected_eps"])
    # Collect only expected columns; preserve everything else in original source.
    e=e[["symbol","event_date","actual_eps","expected_eps"]].copy()
    e["symbol"]=e.symbol.astype(str).str.upper().str.strip()
    e["event_date"]=pd.to_datetime(e.event_date,errors="coerce",utc=True).dt.tz_localize(None).dt.normalize()
    for col in ["actual_eps","expected_eps"]:
        e[col]=pd.to_numeric(e[col],errors="coerce")
    e=e.dropna(subset=["event_date","actual_eps","expected_eps"])
    if symbols: e=e[e.symbol.isin(symbols)]
    e=e.drop_duplicates(["symbol","event_date"],keep=False) # ambiguous records quarantined
    # This is NOT a verified point-in-time analyst estimate.
    e["eps_surprise_abs"]=e.actual_eps-e.expected_eps
    e["eps_surprise_scaled"]=e.eps_surprise_abs/(e.expected_eps.abs()+0.01)
    e["estimate_point_in_time_verified"]=False
    e["announcement_time_verified"]=False
    e["source"]="kaggle_historical_earnings"
    # Don't ingest multi-GB price file at once.
    prices=[]
    for chunk in pd.read_csv(prices_path,chunksize=250000,low_memory=False):
        p=rename(chunk,ALIASES,["symbol","price_date","close"])
        p=p[["symbol","price_date","close"]].copy()
        p["symbol"]=p.symbol.astype(str).str.upper().str.strip()
        if symbols: p=p[p.symbol.isin(symbols)]
        if not p.empty: prices.append(p)
    if not prices: raise ValueError("No prices found for chosen symbols")
    p=pd.concat(prices,ignore_index=True)
    p["price_date"]=pd.to_datetime(p.price_date,utc=True,errors="coerce").dt.tz_localize(None).dt.normalize()
    p["close"]=pd.to_numeric(p.close,errors="coerce")
    p=p.dropna(subset=["price_date","close"]).sort_values(["symbol","price_date"])
    p=p.drop_duplicates(["symbol","price_date"],keep=False)
    p["next_price_date"]=p.groupby("symbol").price_date.shift(-1)
    p["next_close"]=p.groupby("symbol").close.shift(-1)
    results=[]
    # Strictly later sessions: do not pretend the unknown release time makes same-day price safe.
    for sym, ev in e.groupby("symbol"):
        sub=p[p.symbol.eq(sym)].copy()
        if sub.empty: continue
        sub=sub.sort_values("price_date").drop(columns=["symbol"])
        ev=ev.sort_values("event_date")
        event= pd.merge_asof(ev,sub,left_on="event_date",right_on="price_date",
                            direction="forward",allow_exact_matches=False)
        event=event.rename(columns={"price_date":"first_session_after_event","close":"entry_close",
                                    "next_price_date":"exit_session","next_close":"exit_close"})
        event["post_event_return"]=event.exit_close/event.entry_close-1
        event["stock_direction"]=np.where(event.post_event_return.notna(),
                                          (event.post_event_return>0).astype(int),np.nan)
        results.append(event)
    if not results: raise ValueError("No valid matching companies found")
    result=pd.concat(results,ignore_index=True)
    result["timing_policy"]="first_close_strictly_after_report_date_to_following_close"
    result["research_ready"]=False
    cols=["symbol","event_date","actual_eps","expected_eps","eps_surprise_abs",
          "eps_surprise_scaled","first_session_after_event","entry_close",
          "exit_session","exit_close","post_event_return","stock_direction",
          "estimate_point_in_time_verified","announcement_time_verified",
          "research_ready","timing_policy","source"]
    result=result[cols]
    dest=out/"earn_events_PRELIMINARY_NOT_FOR_FINAL_TRAINING.csv"
    result.to_csv(dest,index=False)
    summary={
      "source_earnings_rows_usable":len(e),
      "event_rows_with_price_match":int(result.entry_close.notna().sum()),
      "event_rows_with_two_closes":int(result.post_event_return.notna().sum()),
      "distinct_stocks":int(result.symbol.nunique()),
      "point_in_time_estimates_verified":0,
      "research_ready_rows":0,
    }
    pd.Series(summary).to_csv(out/"validation_summary.csv",header=["value"])
    print("Created:",dest)
    print(pd.Series(summary).to_string())
    print("WARNING: This dataset is EXPLORATORY ONLY. Verify point-in-time estimates, exact release timestamps, text availability and licensing before final research.")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--earnings",required=True)
    ap.add_argument("--prices",required=True)
    ap.add_argument("--out",default="outputs")
    ap.add_argument("--symbols",default="AAPL,NVDA,NFLX,TSLA")
    a=ap.parse_args()
    run(a.earnings,a.prices,a.out,set(t.strip().upper() for t in a.symbols.split(",") if t.strip()))
