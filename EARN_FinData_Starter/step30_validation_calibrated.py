import json
import re
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
S38 = ROOT / "outputs" / "step22"
S40 = ROOT / "outputs" / "step24"
S42 = ROOT / "outputs" / "step26"
S45 = ROOT / "outputs" / "step29"
OUT = ROOT / "outputs" / "step30"
OUT.mkdir(parents=True, exist_ok=True)

SUB_ZIP = DATA / "submissions.zip"
FACTS_ZIP = DATA / "companyfacts.zip"
ET_TZ = ZoneInfo("America/New_York")

REV_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss"]
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]


def map_top_symbols_to_ciks(earn_df: pd.DataFrame, keep_46: set[str], max_extra: int = 360) -> pd.DataFrame:
    cache = OUT / "scaled_ticker_cik_map.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"cik": str})

    # Choose top liquid symbols with >=20 earnings rows (always keeping our 46 news-covered symbols)
    counts = earn_df["symbol"].value_counts()
    cand_syms = list(keep_46) + [s for s in counts.index if s not in keep_46 and counts[s] >= 20][:max_extra * 2]
    cand_set = set(cand_syms)

    with zipfile.ZipFile(FACTS_ZIP, "r") as zf_f:
        fact_ciks = [n for n in zf_f.namelist() if n.startswith("CIK") and n.endswith(".json")]

    ticker_pat = re.compile(rb'"tickers"\s*:\s*(\[[^\]]*\])')
    mapping = {}
    with zipfile.ZipFile(SUB_ZIP, "r") as zf_s:
        sub_names = set(zf_s.namelist())
        for fn in fact_ciks:
            if fn not in sub_names:
                continue
            with zf_s.open(fn) as f:
                head = f.read(4096)
            m = ticker_pat.search(head)
            if not m:
                continue
            try:
                tlist = json.loads(m.group(1).decode("utf-8", errors="ignore"))
            except Exception:
                continue
            for t in tlist:
                tu = str(t).upper().strip()
                if tu in cand_set and tu not in mapping:
                    mapping[tu] = fn[3:13]
            if len(mapping) >= len(keep_46) + max_extra and keep_46.issubset(mapping.keys()):
                break

    # Keep keep_46 + up to max_extra sorted by earnings count
    extra = [s for s in cand_syms if s not in keep_46 and s in mapping][:max_extra]
    final_syms = sorted(list(keep_46 & set(mapping.keys()))) + extra
    rows = [{"symbol": s, "cik": mapping[s]} for s in final_syms]
    out_df = pd.DataFrame(rows)
    out_df.to_csv(cache, index=False)
    print(f"Mapped {len(out_df)} symbols to SEC CIKs (including {len(keep_46 & set(out_df['symbol']))}/{len(keep_46)} news symbols).")
    return out_df


def classify_et_session(acc_str: str):
    if not acc_str:
        return "unknown"
    try:
        dt_et = pd.to_datetime(acc_str, utc=True).tz_convert(ET_TZ)
        hhmm = dt_et.hour * 60 + dt_et.minute
        if hhmm < 9 * 60 + 30:
            return "pre"
        if hhmm < 16 * 60:
            return "intraday"
        return "post"
    except Exception:
        return "unknown"


def extract_sec_8k_and_xbrl(cik_df: pd.DataFrame):
    cik_to_sym = {str(r["cik"]).zfill(10): r["symbol"] for _, r in cik_df.iterrows()}
    target_ciks = set(cik_to_sym.keys())

    # 1. 8-K Item 2.02 filings from submissions.zip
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
                for i, form in enumerate(forms):
                    if form not in {"8-K", "8-K/A"}:
                        continue
                    it_val = items_l[i] if i < len(items_l) else ""
                    it_str = ",".join(str(x) for x in it_val) if isinstance(it_val, list) else str(it_val or "")
                    is_202 = "2.02" in it_str
                    if not is_202:
                        continue
                    sess = classify_et_session(accdts[i] if i < len(accdts) else "")
                    if sess not in {"pre", "post"}:
                        continue
                    filings_rows.append({
                        "symbol": sym,
                        "is_202": is_202,
                        "filing_date": fdates[i] if i < len(fdates) else "",
                        "sec_session": sess,
                    })

    filings = pd.DataFrame(filings_rows)
    filings["filing_date"] = pd.to_datetime(filings["filing_date"], errors="coerce")
    filings = filings.dropna(subset=["filing_date"]).sort_values(["symbol", "filing_date", "is_202"], ascending=[True, True, False])
    filings = filings.drop_duplicates(["symbol", "filing_date"], keep="first")

    # 2. XBRL quarterly fundamentals from companyfacts.zip
    xbrl_rows = []
    with zipfile.ZipFile(FACTS_ZIP, "r") as zf_f:
        names = set(zf_f.namelist())
        for cik, sym in cik_to_sym.items():
            fn = f"CIK{cik}.json"
            if fn not in names:
                continue
            with zf_f.open(fn) as f:
                ug = json.load(f).get("facts", {}).get("us-gaap", {})
            for met, tlist, unit_name in [("rev", REV_TAGS, "USD"), ("ni", NI_TAGS, "USD"), ("eps", EPS_TAGS, "USD/shares")]:
                for prio, tag in enumerate(tlist):
                    if tag not in ug:
                        continue
                    for it in ug[tag].get("units", {}).get(unit_name, []):
                        if it.get("form") not in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
                            continue
                        s = pd.to_datetime(it.get("start"), errors="coerce")
                        e = pd.to_datetime(it.get("end"), errors="coerce")
                        fd = pd.to_datetime(it.get("filed"), errors="coerce")
                        if pd.isna(s) or pd.isna(e) or pd.isna(fd):
                            continue
                        if not (65 <= (e - s).days <= 115):
                            continue
                        xbrl_rows.append({"symbol": sym, "metric": met, "prio": prio, "period_end": e, "filed_date": fd, "val": float(it["val"])})

    xdf = pd.DataFrame(xbrl_rows).sort_values(["symbol", "metric", "period_end", "filed_date", "prio"])
    xdf = xdf.drop_duplicates(["symbol", "metric", "period_end", "filed_date"], keep="first")
    xbrl_by_sym = {
        (sym, met): grp.sort_values("filed_date").reset_index(drop=True)
        for (sym, met), grp in xdf.groupby(["symbol", "metric"])
    }
    return filings, xbrl_by_sym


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

    # Cross-sectional market regime features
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


def pit_features(xbrl_by_sym, sym, cutoff_date):
    res = {"pit_eps_yoy_diff": np.nan, "pit_eps_sue_4q": np.nan, "pit_rev_yoy_growth": np.nan, "pit_net_margin": np.nan}
    eps_df = xbrl_by_sym.get((sym, "eps"))
    rev_df = xbrl_by_sym.get((sym, "rev"))
    ni_df = xbrl_by_sym.get((sym, "ni"))
    if ni_df is not None and rev_df is not None:
        ni_a = ni_df[ni_df["filed_date"] < cutoff_date]
        rv_a = rev_df[rev_df["filed_date"] < cutoff_date]
        if not ni_a.empty and not rv_a.empty:
            ni_l = ni_a.sort_values(["period_end", "filed_date"]).iloc[-1]["val"]
            rv_l = rv_a.sort_values(["period_end", "filed_date"]).iloc[-1]["val"]
            if abs(rv_l) > 1e5:
                res["pit_net_margin"] = float(np.clip(ni_l / abs(rv_l), -2.0, 2.0))
    for met, key, is_eps in [("eps", "pit_eps_yoy_diff", True), ("rev", "pit_rev_yoy_growth", False)]:
        df = xbrl_by_sym.get((sym, met))
        if df is None:
            continue
        av = df[df["filed_date"] < cutoff_date]
        if av.empty:
            continue
        kn = av.sort_values(["period_end", "filed_date"]).drop_duplicates("period_end", keep="last").sort_values("period_end")
        if len(kn) >= 5:
            lq = kn.iloc[-1]
            diffs = (lq["period_end"] - kn["period_end"]).dt.days
            py = kn[(diffs >= 330) & (diffs <= 400)]
            if not py.empty:
                pq = py.iloc[-1]
                if is_eps:
                    yoy = lq["val"] - pq["val"]
                    res[key] = float(np.clip(yoy, -10.0, 10.0))
                    vals = kn["val"].to_numpy()
                    if len(vals) >= 8:
                        sd = np.std((vals[4:] - vals[:-4])[:-1])
                        if sd > 1e-4:
                            res["pit_eps_sue_4q"] = float(np.clip(yoy / sd, -5.0, 5.0))
                elif abs(pq["val"]) > 1e5:
                    res[key] = float(np.clip((lq["val"] - pq["val"]) / abs(pq["val"]), -2.0, 2.0))
    return res


def selective_curve(y_true, probs, val_probs, target_name, regime_name):
    rows = []
    if len(val_probs) == 0:
        raise ValueError(f"Empty validation predictions: {target_name}, {regime_name}")
    if len(y_true) == 0 or len(y_true) != len(probs):
        raise ValueError(f"Invalid test predictions: {target_name}, {regime_name}")
    if not np.all(np.isfinite(val_probs)) or not np.all(np.isfinite(probs)):
        raise ValueError("Non-finite prediction probabilities detected.")
    # Calibration uses validation predictions only.
    val_conf = np.abs(val_probs - 0.5)
    test_conf = np.abs(probs - 0.5)
    for cov in [1.0, 0.50, 0.25, 0.15]:
        if cov == 1.0:
            thresh = -np.inf
        else:
            thresh = float(np.quantile(val_conf, 1.0 - cov))
        # Apply the frozen validation threshold to test predictions.
        sel = test_conf >= thresh
        yt = y_true[sel]
        selected_probs = probs[sel]
        pr = (selected_probs >= 0.5).astype(int)
        auc = (
            roc_auc_score(yt, selected_probs)
            if len(np.unique(yt)) > 1 else np.nan
        )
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
            "mcc": (
                float(matthews_corrcoef(yt, pr))
                if len(np.unique(pr)) > 1 and len(np.unique(yt)) > 1 else 0.0
            ),
        })
    return rows


def main():
    earn = pd.read_csv(DATA / "earnings_latest.csv", low_memory=False)
    earn["symbol"] = earn["symbol"].astype(str).str.strip().str.upper()
    earn["event_date"] = pd.to_datetime(earn["date"], errors="coerce").dt.normalize()
    earn = earn.dropna(subset=["symbol", "event_date"]).drop_duplicates(["symbol", "event_date"], keep=False).copy()

    keep_46 = set(pd.read_csv(S42 / "ticker_cik_map.csv")["symbol"].unique())
    cik_df = map_top_symbols_to_ciks(earn, keep_46, max_extra=360)
    target_syms = set(cik_df["symbol"].unique())

    filings, xbrl_by_sym = extract_sec_8k_and_xbrl(cik_df)
    prices = load_prices_for_symbols(target_syms)

    stock_data = {s: grp.sort_values("date").reset_index(drop=True) for s, grp in prices.groupby("symbol")}
    fil_by_sym = {s: grp for s, grp in filings.groupby("symbol")}

    sub_earn = earn[earn["symbol"].isin(target_syms)].sort_values(["symbol", "event_date"]).copy()
    events_rows = []
    past_moves = {}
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
        fdate = f_row["filing_date"]
        sess = f_row["sec_session"]
        stock = stock_data.get(sym)
        if stock is None:
            continue

        pre_c = stock.index[stock["date"] < fdate] if sess == "pre" else stock.index[stock["date"] <= fdate]
        post_c = stock.index[stock["date"] >= fdate] if sess == "pre" else stock.index[stock["date"] > fdate]
        if len(pre_c) == 0 or len(post_c) == 0:
            continue
        i_pre, i_post = int(pre_c[-1]), int(post_c[0])
        if i_post != i_pre + 1 or i_post + 6 >= len(stock):
            continue
        pre_row = stock.iloc[i_pre]
        post_row = stock.iloc[i_post]
        ret_imm = post_row["split_corrected_return"]
        if pd.isna(ret_imm) or abs(ret_imm) > 0.35 or (post_row["date"] - pre_row["date"]).days > 5:
            continue
        pead_5d = float(np.prod(1.0 + stock.iloc[i_post + 1:i_post + 6]["split_corrected_return"].fillna(0.0).to_numpy()) - 1.0)

        pf = pit_features(xbrl_by_sym, sym, fdate)
        hm = past_moves.get(sym, [])
        hist_abs = float(np.mean(hm[-4:])) if hm else np.nan
        past_moves.setdefault(sym, []).append(abs(float(ret_imm)))

        events_rows.append({
            "symbol": sym,
            "is_news46": sym in keep_46,
            "filing_date": fdate,
            "event_date": ed,
            "pead_target_end_date": stock.iloc[i_post + 5]["date"],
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
            **pf,
        })

    df = pd.DataFrame(events_rows)
    # Event matching and PEAD boundary diagnostics
    df["filing_date"] = pd.to_datetime(df["filing_date"])
    df["event_date"] = pd.to_datetime(df["event_date"])
    df["pead_target_end_date"] = pd.to_datetime(df["pead_target_end_date"])
    duplicate_assignments = df[
        df.duplicated(["symbol", "filing_date"], keep=False)
    ].sort_values(["symbol", "filing_date", "event_date"])
    duplicate_assignments.to_csv(
        OUT / "step30_event_matching_duplicates_audit.csv",
        index=False,
    )
    print(
        "Duplicate filing assignments:",
        duplicate_assignments[["symbol", "filing_date"]]
        .drop_duplicates().shape[0],
    )
    train_crossings = (
        (df["split"] == "train") &
        (df["pead_target_end_date"] >= pd.Timestamp("2019-01-01"))
    )
    val_crossings = (
        (df["split"] == "validation") &
        (df["pead_target_end_date"] >= pd.Timestamp("2020-01-01"))
    )
    print("Train PEAD targets crossing into validation:", int(train_crossings.sum()))
    print("Validation PEAD targets crossing into test:", int(val_crossings.sum()))
    print(f"Scaled SEC-verified dataset: total={len(df)}, symbols={df['symbol'].nunique()}, splits={df['split'].value_counts().to_dict()}")
    print(f"News46 subset inside scaled dataset: {df[df['is_news46']]['split'].value_counts().to_dict()}")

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

        # Compare Training on 46 stocks vs Training on ALL ~400 stocks -> Ensemble (Logistic + HistGB + MLP)
        for train_scope, tr_mask, va_mask in [
            ("Train46_EvalNews46", tr_all & n46, va_all & n46),
            ("TrainScaled400_EvalNews46", tr_all, va_all & n46),
            ("TrainScaled400_EvalAll400", tr_all, va_all),
        ]:
            te_mask = (te_all & n46) if "EvalNews46" in train_scope else te_all

            # Ensemble of Logistic + HistGB + MLP
            pipe_log = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42))])
            pipe_log.fit(X_use[tr_mask], y[tr_mask])
            p_log_val = pipe_log.predict_proba(X_use[va_mask])[:, 1]
            p_log_te = pipe_log.predict_proba(X_use[te_mask])[:, 1]

            gb = HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=4,
                learning_rate=0.05,
                min_samples_leaf=30,
                random_state=42,
            )
            gb.fit(X_use[tr_mask], y[tr_mask])
            p_gb_val = gb.predict_proba(X_use[va_mask])[:, 1]
            p_gb_te = gb.predict_proba(X_use[te_mask])[:, 1]

            pipe_mlp = Pipeline([
                ("sc", StandardScaler()),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    alpha=1.0,
                    max_iter=300,
                    early_stopping=True,
                    random_state=42,
                )),
            ])
            pipe_mlp.fit(X_use[tr_mask], y[tr_mask])
            p_mlp_val = pipe_mlp.predict_proba(X_use[va_mask])[:, 1]
            p_mlp_te = pipe_mlp.predict_proba(X_use[te_mask])[:, 1]

            p_ens_val = (p_log_val + p_gb_val + p_mlp_val) / 3.0
            p_ens_te = (p_log_te + p_gb_te + p_mlp_te) / 3.0
            all_curves.extend(
                selective_curve(
                    y[te_mask],
                    p_ens_te,
                    p_ens_val,
                    t_name,
                    train_scope,
                )
            )

    curve_df = pd.DataFrame(all_curves)
    curve_df.to_csv(
        OUT / "scaled_and_selective_accuracy_VALIDATION_CALIBRATED.csv",
        index=False,
    )
    print("\n=== STEP 30: SCALING TO 400+ STOCKS & SELECTIVE CONFIDENCE CURVES ===")
    print(curve_df.to_string(index=False))


if __name__ == "__main__":
    main()
