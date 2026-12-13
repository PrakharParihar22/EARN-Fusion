"""Clean Step 30 V2: Item 2.02 8-K/8-K/A + Acceptance Timestamps + 1-to-1 Filing Deduplication
+ PEAD Boundary Audit/Purge + Period-Matched PIT Net Margin + Validation-Calibrated Curves.

Preserves original `scaled_and_selective_accuracy.csv` and prior `VALIDATION_CALIBRATED.csv`.
Writes:
  - outputs/step30/step30_duplicate_summary.csv
  - outputs/step30/step30_pead_boundary_audit.csv
  - outputs/step30/scaled_universe_summary_V2.csv
  - outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "final_research" / "src"))

from data_utils import compute_pead_purge_masks, compute_pit_xbrl_features, extract_xbrl_for_symbols  # noqa: E402
from metrics import expected_calibration_error  # noqa: E402

DATA = ROOT / "data"
S42 = ROOT / "outputs" / "step26"
OUT = ROOT / "outputs" / "step30"
OUT.mkdir(parents=True, exist_ok=True)

SUB_ZIP = DATA / "submissions.zip"
FACTS_ZIP = DATA / "companyfacts.zip"
ET_TZ = ZoneInfo("America/New_York")


def classify_et_session_with_ts(acc_str: str) -> tuple[str | None, str]:
    if not acc_str:
        return None, "unknown"
    try:
        dt_et = pd.to_datetime(acc_str, utc=True).tz_convert(ET_TZ)
        hhmm = dt_et.hour * 60 + dt_et.minute
        if hhmm < 9 * 60 + 30:
            sess = "pre"
        elif hhmm < 16 * 60:
            sess = "intraday"
        else:
            sess = "post"
        return dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"), sess
    except Exception:
        return None, "unknown"


def extract_sec_item202_filings(cik_df: pd.DataFrame) -> pd.DataFrame:
    cik_to_sym = {str(r["cik"]).zfill(10): r["symbol"] for _, r in cik_df.iterrows()}
    target_ciks = set(cik_to_sym.keys())

    filings_rows = []
    with zipfile.ZipFile(SUB_ZIP, "r") as zf_s:
        by_cik = {}
        for n in zf_s.namelist():
            if n.startswith("CIK") and len(n) >= 13 and n[3:13] in target_ciks:
                by_cik.setdefault(n[3:13], []).append(n)
        for cik, flist in by_cik.items():
            sym = cik_to_sym[cik]
            for fn in sorted(flist):
                with zf_s.open(fn) as f:
                    obj = json.load(f)
                blk = obj["filings"]["recent"] if "filings" in obj and "recent" in obj["filings"] else obj
                forms = blk.get("form", [])
                fdates = blk.get("filingDate", [])
                accdts = blk.get("acceptanceDateTime", [])
                items_l = blk.get("items", [])
                accns = blk.get("accessionNumber", [])
                for i, form in enumerate(forms):
                    if form not in {"8-K", "8-K/A"}:
                        continue
                    it_val = items_l[i] if i < len(items_l) else ""
                    it_str = ",".join(str(x) for x in it_val) if isinstance(it_val, list) else str(it_val or "")
                    if "2.02" not in it_str:
                        continue
                    acc_raw = accdts[i] if i < len(accdts) else ""
                    et_str, sess = classify_et_session_with_ts(acc_raw)
                    if sess not in {"pre", "post"}:
                        continue
                    filings_rows.append({
                        "symbol": sym,
                        "form": form,
                        "is_202": True,
                        "filing_date": fdates[i] if i < len(fdates) else "",
                        "sec_acceptance_utc": acc_raw,
                        "sec_acceptance_et": et_str,
                        "sec_session": sess,
                        "sec_accession_number": accns[i] if i < len(accns) else "",
                    })

    filings = pd.DataFrame(filings_rows)
    filings["filing_date"] = pd.to_datetime(filings["filing_date"], errors="coerce")
    filings = filings.dropna(subset=["filing_date"]).sort_values(["symbol", "filing_date", "sec_acceptance_utc"])
    filings = filings.drop_duplicates(["symbol", "filing_date"], keep="first")
    return filings


def load_prices_for_symbols(syms: set[str]) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(DATA / "stock_prices_latest.csv", chunksize=300_000, low_memory=False):
        chunk.columns = chunk.columns.str.strip().str.lower()
        chunk["symbol"] = chunk["symbol"].astype(str).str.strip().str.upper()
        part = chunk[chunk["symbol"].isin(syms)].copy()
        if not part.empty:
            parts.append(part)
    prices = pd.concat(parts, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    for col in ["open", "high", "low", "close", "volume", "split_coefficient"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices.dropna(subset=["symbol", "date", "close"]).sort_values(["symbol", "date"])
    prices = prices.drop_duplicates(["symbol", "date"], keep="first").reset_index(drop=True)

    prices["previous_close"] = prices.groupby("symbol")["close"].shift(1)
    prices["split_corrected_return"] = prices["close"] * prices["split_coefficient"].fillna(1.0) / prices["previous_close"] - 1.0

    mkt_daily = prices.groupby("date")["split_corrected_return"].agg(mkt_eq_return="mean", mkt_cs_std="std").reset_index()
    mkt_daily["mkt_mom_5d"] = (1.0 + mkt_daily["mkt_eq_return"]).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1.0
    mkt_daily["mkt_mom_20d"] = (1.0 + mkt_daily["mkt_eq_return"]).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1.0
    mkt_daily["mkt_vol_20d"] = mkt_daily["mkt_eq_return"].rolling(20, min_periods=20).std()
    prices = prices.merge(mkt_daily, on="date", how="left")
    prices["excess_return"] = prices["split_corrected_return"] - prices["mkt_eq_return"]

    g = prices.groupby("symbol")
    prices["return_1d"] = prices["split_corrected_return"]
    prices["excess_1d"] = prices["excess_return"]
    for w in [3, 5, 10, 20]:
        prices[f"momentum_{w}d"] = g["split_corrected_return"].transform(lambda s: (1.0 + s).rolling(w, min_periods=w).apply(np.prod, raw=True) - 1.0)
        prices[f"excess_mom_{w}d"] = g["excess_return"].transform(lambda s: (1.0 + s).rolling(w, min_periods=w).apply(np.prod, raw=True) - 1.0)
        prices[f"volatility_{w}d"] = g["split_corrected_return"].transform(lambda s: s.rolling(w, min_periods=w).std())
    vol_ma = g["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    prices["volume_ratio_20d"] = prices["volume"] / vol_ma.replace(0, np.nan)
    prices["hl_range"] = (prices["high"] - prices["low"]) / prices["close"].replace(0, np.nan)
    return prices


def selective_curve(y_true, probs, val_probs, target_name, regime_name):
    if len(val_probs) == 0:
        raise ValueError(f"Empty validation predictions: {target_name}, {regime_name}")
    if len(y_true) == 0 or len(y_true) != len(probs):
        raise ValueError(f"Invalid test predictions: {target_name}, {regime_name}")
    if not np.all(np.isfinite(val_probs)) or not np.all(np.isfinite(probs)):
        raise ValueError("Non-finite prediction probabilities detected.")

    val_conf = np.abs(val_probs - 0.5)
    test_conf = np.abs(probs - 0.5)
    rows = []
    for cov in [1.0, 0.50, 0.25, 0.15]:
        thresh = -np.inf if cov == 1.0 else float(np.quantile(val_conf, 1.0 - cov))
        sel = test_conf >= thresh
        yt = y_true[sel]
        selected_probs = np.clip(probs[sel], 1e-7, 1.0 - 1e-7)
        pr = (selected_probs >= 0.5).astype(int)
        auc = roc_auc_score(yt, selected_probs) if len(np.unique(yt)) > 1 else np.nan
        rows.append({
            "target": target_name,
            "regime": regime_name,
            "coverage": cov,
            "calibration_threshold": thresh,
            "actual_test_coverage": float(sel.mean()),
            "n_selected": int(sel.sum()),
            "accuracy": float(accuracy_score(yt, pr)) if len(yt) > 0 else np.nan,
            "balanced_accuracy": float(balanced_accuracy_score(yt, pr)) if len(yt) > 0 else np.nan,
            "roc_auc": float(auc) if not np.isnan(auc) else np.nan,
            "mcc": float(matthews_corrcoef(yt, pr)) if len(np.unique(pr)) > 1 and len(np.unique(yt)) > 1 else 0.0,
            "brier": float(brier_score_loss(yt, selected_probs)) if len(yt) > 0 else np.nan,
            "ece": expected_calibration_error(yt, selected_probs) if len(yt) > 0 else np.nan,
        })
    return rows


def main():
    earn = pd.read_csv(DATA / "earnings_latest.csv", low_memory=False)
    earn["symbol"] = earn["symbol"].astype(str).str.strip().str.upper()
    earn["event_date"] = pd.to_datetime(earn["date"], errors="coerce").dt.normalize()
    earn = earn.dropna(subset=["symbol", "event_date"]).drop_duplicates(["symbol", "event_date"], keep=False).copy()

    keep_46 = set(pd.read_csv(S42 / "ticker_cik_map.csv")["symbol"].unique())
    cik_df = pd.read_csv(OUT / "scaled_ticker_cik_map.csv", dtype={"cik": str})
    target_syms = set(cik_df["symbol"].unique())
    cik_to_sym = {str(r["cik"]).zfill(10): r["symbol"] for _, r in cik_df.iterrows()}

    filings = extract_sec_item202_filings(cik_df)
    xbrl_by_sym = extract_xbrl_for_symbols(FACTS_ZIP, cik_to_sym)
    prices = load_prices_for_symbols(target_syms)

    stock_data = {s: grp.sort_values("date").reset_index(drop=True) for s, grp in prices.groupby("symbol")}
    fil_by_sym = {s: grp for s, grp in filings.groupby("symbol")}

    # Candidate matching [-2, +3] calendar days
    sub_earn = earn[earn["symbol"].isin(target_syms)].sort_values(["symbol", "event_date"]).copy()
    cand_rows = []
    for _, ev in sub_earn.iterrows():
        sym = ev["symbol"]
        ed = ev["event_date"]
        f_cand = fil_by_sym.get(sym)
        if f_cand is None:
            continue
        diff = (f_cand["filing_date"] - ed).dt.days
        win = f_cand[(diff >= -2) & (diff <= 3)]
        if win.empty:
            continue
        f_row = win.iloc[(win["filing_date"] - ed).abs().argmin()]
        day_dist = abs((f_row["filing_date"] - ed).days)
        cand_rows.append({
            "symbol": sym,
            "is_news46": sym in keep_46,
            "event_date": ed,
            "filing_date": f_row["filing_date"],
            "day_dist": int(day_dist),
            "sec_session": f_row["sec_session"],
            "sec_acceptance_utc": f_row["sec_acceptance_utc"],
            "sec_acceptance_et": f_row["sec_acceptance_et"],
            "sec_accession_number": f_row["sec_accession_number"],
        })

    cand_df = pd.DataFrame(cand_rows)
    total_matched_before = len(cand_df)
    unique_filings_before = cand_df[["symbol", "filing_date"]].drop_duplicates().shape[0]
    dup_groups = cand_df[cand_df.duplicated(["symbol", "filing_date"], keep=False)]
    n_dup_filings = dup_groups[["symbol", "filing_date"]].drop_duplicates().shape[0]
    n_dup_symbols = int(dup_groups["symbol"].nunique())

    # Ambiguity / 1-to-1 policy: keep closest unique event_date per (symbol, filing_date); drop ties with identical min distance
    cand_df["min_dist"] = cand_df.groupby(["symbol", "filing_date"])["day_dist"].transform("min")
    best_dist = cand_df[cand_df["day_dist"] == cand_df["min_dist"]].copy()
    tie_counts = best_dist.groupby(["symbol", "filing_date"]).size().rename("tie_n")
    best_dist = best_dist.merge(tie_counts, on=["symbol", "filing_date"], how="left")
    ambiguous_ties = int((best_dist["tie_n"] > 1).sum())
    clean_matches = best_dist[best_dist["tie_n"] == 1].sort_values(["symbol", "filing_date"]).reset_index(drop=True)

    pd.DataFrame([{
        "total_matched_before_dedup": int(total_matched_before),
        "unique_sec_filings": int(unique_filings_before),
        "duplicate_filing_assignments": int(n_dup_filings),
        "duplicate_rows_total": int(len(dup_groups)),
        "symbols_with_duplicates": int(n_dup_symbols),
        "ambiguous_equidistant_ties_rejected": int(ambiguous_ties),
        "final_1to1_matched_filings": int(len(clean_matches)),
    }]).to_csv(OUT / "step30_duplicate_summary.csv", index=False)

    events_rows = []
    past_moves = {}
    beyond_obs = 0
    for _, cm in clean_matches.iterrows():
        sym = cm["symbol"]
        fdate = cm["filing_date"]
        sess = cm["sec_session"]
        stock = stock_data.get(sym)
        if stock is None:
            continue
        pre_c = stock.index[stock["date"] < fdate] if sess == "pre" else stock.index[stock["date"] <= fdate]
        post_c = stock.index[stock["date"] >= fdate] if sess == "pre" else stock.index[stock["date"] > fdate]
        if len(pre_c) == 0 or len(post_c) == 0:
            continue
        i_pre, i_post = int(pre_c[-1]), int(post_c[0])
        if i_post != i_pre + 1:
            continue
        if i_post + 6 >= len(stock):
            beyond_obs += 1
            continue
        pre_row = stock.iloc[i_pre]
        post_row = stock.iloc[i_post]
        ret_imm = post_row["split_corrected_return"]
        if pd.isna(ret_imm) or abs(ret_imm) > 0.35 or (post_row["date"] - pre_row["date"]).days > 5:
            continue
        pead_5d = float(np.prod(1.0 + stock.iloc[i_post + 1:i_post + 6]["split_corrected_return"].fillna(0.0).to_numpy()) - 1.0)

        pf = compute_pit_xbrl_features(xbrl_by_sym, sym, fdate)
        hm = past_moves.get(sym, [])
        hist_abs = float(np.mean(hm[-4:])) if hm else np.nan
        past_moves.setdefault(sym, []).append(abs(float(ret_imm)))

        events_rows.append({
            "symbol": sym,
            "is_news46": bool(cm["is_news46"]),
            "filing_date": fdate,
            "event_date": cm["event_date"],
            "sec_acceptance_utc": cm["sec_acceptance_utc"],
            "sec_acceptance_et": cm["sec_acceptance_et"],
            "pead_target_end_date": pd.Timestamp(stock.iloc[i_post + 5]["date"]),
            "split": "train" if fdate < pd.Timestamp("2019-01-01") else ("validation" if fdate < pd.Timestamp("2020-01-01") else "test"),
            "imm_return": float(ret_imm),
            "imm_abs_return": abs(float(ret_imm)),
            "imm_direction": int(ret_imm > 0),
            "imm_excess_direction": int(post_row["excess_return"] > 0),
            "pead_5d_direction": int(pead_5d > 0),
            "return_1d": pre_row["return_1d"],
            "excess_1d": pre_row["excess_1d"],
            "momentum_3d": pre_row["momentum_3d"],
            "momentum_5d": pre_row["momentum_5d"],
            "momentum_10d": pre_row["momentum_10d"],
            "momentum_20d": pre_row["momentum_20d"],
            "excess_mom_5d": pre_row["excess_mom_5d"],
            "excess_mom_20d": pre_row["excess_mom_20d"],
            "volatility_5d": pre_row["volatility_5d"],
            "volatility_20d": pre_row["volatility_20d"],
            "volume_ratio_20d": pre_row["volume_ratio_20d"],
            "hl_range": pre_row["hl_range"],
            "mkt_mom_5d": pre_row["mkt_mom_5d"],
            "mkt_mom_20d": pre_row["mkt_mom_20d"],
            "mkt_vol_20d": pre_row["mkt_vol_20d"],
            "mkt_cs_std": pre_row["mkt_cs_std"],
            "is_post_session": float(sess == "post"),
            "hist_4q_abs_move": hist_abs,
            **{k: pf[k] for k in ["pit_eps_yoy_diff", "pit_eps_sue_4q", "pit_rev_yoy_growth", "pit_net_margin"]},
        })

    df = pd.DataFrame(events_rows)
    pead_keep, pead_stats = compute_pead_purge_masks(df)
    pd.DataFrame([{
        "total_clean_events": int(len(df)),
        "beyond_market_obs_dropped": int(beyond_obs),
        **pead_stats,
    }]).to_csv(OUT / "step30_pead_boundary_audit.csv", index=False)

    splits_dict = df["split"].value_counts().to_dict()
    n46_dict = df[df["is_news46"]]["split"].value_counts().to_dict()
    pd.DataFrame([{
        "total_events": int(len(df)),
        "symbols": int(df["symbol"].nunique()),
        "train_n": int(splits_dict.get("train", 0)),
        "validation_n": int(splits_dict.get("validation", 0)),
        "test_n": int(splits_dict.get("test", 0)),
        "news46_train_n": int(n46_dict.get("train", 0)),
        "news46_val_n": int(n46_dict.get("validation", 0)),
        "news46_test_n": int(n46_dict.get("test", 0)),
    }]).to_csv(OUT / "scaled_universe_summary_V2.csv", index=False)

    tr_all = (df["split"] == "train").to_numpy()
    va_all = (df["split"] == "validation").to_numpy()
    te_all = (df["split"] == "test").to_numpy()
    n46 = df["is_news46"].to_numpy()

    med_abs = df.loc[tr_all, "imm_abs_return"].median()
    df["imm_big_mover"] = (df["imm_abs_return"] > med_abs).astype(int)

    feat_cols = [
        "return_1d", "excess_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
        "excess_mom_5d", "excess_mom_20d", "volatility_5d", "volatility_20d", "volume_ratio_20d",
        "hl_range", "mkt_mom_5d", "mkt_mom_20d", "mkt_vol_20d", "mkt_cs_std",
        "is_post_session", "hist_4q_abs_move",
        "pit_eps_yoy_diff", "pit_eps_sue_4q", "pit_rev_yoy_growth", "pit_net_margin",
    ]
    for col in feat_cols:
        med = df.loc[tr_all, col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(med) else med)

    X_all = df[feat_cols].to_numpy(dtype=np.float32)

    all_curves = []
    for t_name, t_col in [
        ("Immediate_Direction", "imm_direction"),
        ("Immediate_Excess_Direction", "imm_excess_direction"),
        ("PEAD_5d_Direction", "pead_5d_direction"),
        ("Immediate_BigMover_Volatility", "imm_big_mover"),
    ]:
        y = df[t_col].to_numpy(dtype=np.int64)
        X_use = np.hstack([X_all, df[["imm_return", "imm_abs_return"]].to_numpy(dtype=np.float32)]) if t_name == "PEAD_5d_Direction" else X_all
        # Strict PEAD boundary purge ONLY for PEAD target
        p_ok = pead_keep if t_name == "PEAD_5d_Direction" else np.ones(len(df), dtype=bool)
        s_ok = np.ones(len(df), dtype=bool) if t_name == "PEAD_5d_Direction" else None

        for train_scope, tr_mask, va_mask in [
            ("Train46_EvalNews46", tr_all & n46 & p_ok, va_all & n46 & p_ok),
            ("TrainScaled400_EvalNews46", tr_all & p_ok, va_all & n46 & p_ok),
            ("TrainScaled400_EvalAll400", tr_all & p_ok, va_all & p_ok),
        ]:
            te_mask = (te_all & n46 & p_ok) if "EvalNews46" in train_scope else (te_all & p_ok)

            pipe_log = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42))])
            pipe_log.fit(X_use[tr_mask], y[tr_mask])
            p_log_val = pipe_log.predict_proba(X_use[va_mask])[:, 1]
            p_log_te = pipe_log.predict_proba(X_use[te_mask])[:, 1]

            gb = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.05, min_samples_leaf=30, random_state=42)
            gb.fit(X_use[tr_mask], y[tr_mask])
            p_gb_val = gb.predict_proba(X_use[va_mask])[:, 1]
            p_gb_te = gb.predict_proba(X_use[te_mask])[:, 1]

            pipe_mlp = Pipeline([
                ("sc", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=300, early_stopping=True, random_state=42)),
            ])
            pipe_mlp.fit(X_use[tr_mask], y[tr_mask])
            p_mlp_val = pipe_mlp.predict_proba(X_use[va_mask])[:, 1]
            p_mlp_te = pipe_mlp.predict_proba(X_use[te_mask])[:, 1]

            p_ens_val = (p_log_val + p_gb_val + p_mlp_val) / 3.0
            p_ens_te = (p_log_te + p_gb_te + p_mlp_te) / 3.0
            all_curves.extend(selective_curve(y[te_mask], p_ens_te, p_ens_val, t_name, train_scope))

    curve_df = pd.DataFrame(all_curves)
    curve_df.to_csv(OUT / "scaled_and_selective_accuracy_CLEAN_1TO1.csv", index=False)
    print(f"Step 30 V2 complete: events={len(df)}, symbols={df['symbol'].nunique()}, dup_filings_resolved={n_dup_filings}")


if __name__ == "__main__":
    main()
