import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
S38 = ROOT / "outputs" / "step22"
S40 = ROOT / "outputs" / "step24"
S42 = ROOT / "outputs" / "step26"
OUT = ROOT / "outputs" / "step29"
OUT.mkdir(parents=True, exist_ok=True)

REV_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def load_point_in_time_xbrl(cik_map_df: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame]]:
    """Load quarterly (65-115d) Revenue, Net Income, and Diluted EPS keyed by symbol."""
    cik_to_sym = {str(r["cik"]).zfill(10): r["symbol"] for _, r in cik_map_df.iterrows()}
    records = []
    with zipfile.ZipFile(DATA / "companyfacts.zip", "r") as zf:
        names = set(zf.namelist())
        for cik, sym in cik_to_sym.items():
            fn = f"CIK{cik}.json"
            if fn not in names:
                continue
            with zf.open(fn) as f:
                ug = json.load(f).get("facts", {}).get("us-gaap", {})
            for metric, tag_list, unit_name in [
                ("rev", REV_TAGS, "USD"),
                ("ni", NI_TAGS, "USD"),
                ("eps", EPS_TAGS, "USD/shares"),
            ]:
                for prio, tag in enumerate(tag_list):
                    if tag not in ug:
                        continue
                    items = ug[tag].get("units", {}).get(unit_name, [])
                    for it in items:
                        if it.get("form") not in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
                            continue
                        s = pd.to_datetime(it.get("start"), errors="coerce")
                        e = pd.to_datetime(it.get("end"), errors="coerce")
                        fd = pd.to_datetime(it.get("filed"), errors="coerce")
                        if pd.isna(s) or pd.isna(e) or pd.isna(fd):
                            continue
                        dur = (e - s).days
                        if not (65 <= dur <= 115):
                            continue
                        records.append({
                            "symbol": sym,
                            "metric": metric,
                            "prio": prio,
                            "period_end": e,
                            "filed_date": fd,
                            "val": float(it["val"]),
                        })
    df = pd.DataFrame(records)
    # For each (symbol, metric, period_end), keep earliest filed_date & highest-priority tag
    df = df.sort_values(["symbol", "metric", "period_end", "filed_date", "prio"])
    df = df.drop_duplicates(subset=["symbol", "metric", "period_end", "filed_date"], keep="first")
    out = {}
    for (sym, met), grp in df.groupby(["symbol", "metric"]):
        out.setdefault(sym, {})[met] = grp.sort_values("filed_date").reset_index(drop=True)
    return out


def get_pit_fundamental_features(xbrl_by_sym: dict, sym: str, cutoff_date: pd.Timestamp) -> dict:
    """Strictly use SEC XBRL filings with filed_date < cutoff_date."""
    res = {
        "pit_eps_yoy_diff": np.nan,
        "pit_eps_sue_4q": np.nan,
        "pit_rev_yoy_growth": np.nan,
        "pit_net_margin": np.nan,
        "pit_ni_yoy_diff": np.nan,
    }
    sym_d = xbrl_by_sym.get(sym, {})
    for met in ["eps", "rev", "ni"]:
        df = sym_d.get(met)
        if df is None or df.empty:
            continue
        avail = df[df["filed_date"] < cutoff_date]
        if avail.empty:
            continue
        # Latest observed value for each period_end known before cutoff_date
        known = avail.sort_values(["period_end", "filed_date"]).drop_duplicates("period_end", keep="last").sort_values("period_end")
        if len(known) >= 1 and met == "ni":
            ni_last = known.iloc[-1]["val"]
            if "rev" in sym_d:
                rev_av = sym_d["rev"][sym_d["rev"]["filed_date"] < cutoff_date]
                if not rev_av.empty:
                    rev_k = rev_av.sort_values(["period_end", "filed_date"]).drop_duplicates("period_end", keep="last").sort_values("period_end")
                    if len(rev_k) >= 1 and abs(rev_k.iloc[-1]["val"]) > 1e5:
                        res["pit_net_margin"] = float(np.clip(ni_last / abs(rev_k.iloc[-1]["val"]), -2.0, 2.0))
        if len(known) >= 5:
            last_q = known.iloc[-1]
            # Find same fiscal quarter ~1 year prior (330-400 days earlier)
            diffs_yr = (last_q["period_end"] - known["period_end"]).dt.days
            prior_yr = known[(diffs_yr >= 330) & (diffs_yr <= 400)]
            if not prior_yr.empty:
                prev_q = prior_yr.iloc[-1]
                if met == "eps":
                    yoy = last_q["val"] - prev_q["val"]
                    res["pit_eps_yoy_diff"] = float(np.clip(yoy, -10.0, 10.0))
                    # SUE: YoY change divided by trailing std of YoY changes if >= 6 quarters
                    vals = known["val"].to_numpy()
                    if len(vals) >= 8:
                        yoy_series = vals[4:] - vals[:-4]
                        sd = np.std(yoy_series[:-1]) if len(yoy_series) > 2 else np.std(yoy_series)
                        if sd > 1e-4:
                            res["pit_eps_sue_4q"] = float(np.clip(yoy / sd, -5.0, 5.0))
                elif met == "rev" and abs(prev_q["val"]) > 1e5:
                    res["pit_rev_yoy_growth"] = float(np.clip((last_q["val"] - prev_q["val"]) / abs(prev_q["val"]), -2.0, 2.0))
                elif met == "ni" and abs(prev_q["val"]) > 1e5:
                    res["pit_ni_yoy_diff"] = float(np.clip((last_q["val"] - prev_q["val"]) / abs(prev_q["val"]), -3.0, 3.0))
    return res


def compute_metrics(y_true, probs):
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan
    return {
        "n": int(len(y_true)),
        "pos_rate": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(auc) if not np.isnan(auc) else np.nan,
        "mcc": float(matthews_corrcoef(y_true, preds)) if len(np.unique(preds)) > 1 else 0.0,
    }


def eval_logistic_and_gb(X_tr, y_tr, X_va, y_va, X_te, y_te):
    best_auc, best_pipe = -1.0, None
    for c in C_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        auc = roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1]) if len(np.unique(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc, best_pipe = auc, pipe
    p_log = best_pipe.predict_proba(X_te)[:, 1]

    gb = HistGradientBoostingClassifier(max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=42)
    gb.fit(X_tr, y_tr)
    p_gb = gb.predict_proba(X_te)[:, 1]
    return p_log, p_gb


def main():
    audit = pd.read_csv(S42 / "sec_verified_earnings_audit.csv")
    prices = pd.read_csv(S38 / "news_universe_prices_clean.csv", low_memory=False)
    cik_map = pd.read_csv(S42 / "ticker_cik_map.csv", dtype={"cik": str})
    npz = np.load(S40 / "multibackbone_event_features.npz", allow_pickle=True)

    audit["event_date"] = pd.to_datetime(audit["event_date"])
    audit["entry_date"] = pd.to_datetime(audit["entry_date"])
    audit["sec_filing_date"] = pd.to_datetime(audit["sec_filing_date"], errors="coerce")
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["symbol", "date"]).copy()

    # Equal-weight 46-stock daily market return benchmark for idiosyncratic excess return
    mkt_daily = prices.groupby("date")["split_corrected_return"].mean().rename("mkt_eq_return")
    prices = prices.merge(mkt_daily, on="date", how="left")
    prices["excess_return"] = prices["split_corrected_return"] - prices["mkt_eq_return"]

    g = prices.groupby("symbol")
    prices["return_1d"] = prices["split_corrected_return"]
    prices["excess_1d"] = prices["excess_return"]
    for w in [3, 5, 10, 20]:
        prices[f"momentum_{w}d"] = g["split_corrected_return"].transform(lambda s: (1.0 + s).rolling(w, min_periods=w).apply(np.prod, raw=True) - 1.0)
        prices[f"excess_mom_{w}d"] = g["excess_return"].transform(lambda s: (1.0 + s).rolling(w, min_periods=w).apply(np.prod, raw=True) - 1.0)
        prices[f"volatility_{w}d"] = g["split_corrected_return"].transform(lambda s: s.rolling(w, min_periods=w).std())
    vol_ma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    prices["volume_ratio_20d"] = prices["volume"] / vol_ma20.replace(0, np.nan)
    prices["hl_range"] = (prices["high"] - prices["low"]) / prices["close"].replace(0, np.nan)

    stock_data = {s: grp.sort_values("date").reset_index(drop=True) for s, grp in prices.groupby("symbol")}
    xbrl_by_sym = load_point_in_time_xbrl(cik_map)
    npz_keys = {(str(s), str(d)): i for i, (s, d) in enumerate(zip(npz["symbols"], npz["entry_dates"]))}

    # Precompute past earnings realized absolute move per stock (strictly prior quarters!)
    audit = audit.sort_values(["symbol", "event_date"]).reset_index(drop=True)
    rows = []
    past_abs_moves = {}
    for _, r in audit.iterrows():
        sess = r["sec_release_session"]
        fdate = r["sec_filing_date"]
        if sess not in {"pre", "post"} or pd.isna(fdate):
            continue
        stock = stock_data.get(r["symbol"])
        if stock is None:
            continue
        if sess == "pre":
            pre_c = stock.index[stock["date"] < fdate]
            post_c = stock.index[stock["date"] >= fdate]
        else:
            pre_c = stock.index[stock["date"] <= fdate]
            post_c = stock.index[stock["date"] > fdate]
        if len(pre_c) == 0 or len(post_c) == 0:
            continue
        i_pre, i_post = int(pre_c[-1]), int(post_c[0])
        if i_post != i_pre + 1 or i_post + 10 >= len(stock):
            continue
        pre_row = stock.iloc[i_pre]
        post_row = stock.iloc[i_post]
        ret_imm = post_row["split_corrected_return"]
        if pd.isna(ret_imm) or abs(ret_imm) > 0.30 or (post_row["date"] - pre_row["date"]).days > 5:
            continue

        # Multi-day PEAD drift strictly AFTER immediate reaction (entry=i_post -> +5d, +10d)
        pead_5d = float(np.prod(1.0 + stock.iloc[i_post + 1:i_post + 6]["split_corrected_return"].fillna(0.0).to_numpy()) - 1.0)
        pead_10d = float(np.prod(1.0 + stock.iloc[i_post + 1:i_post + 11]["split_corrected_return"].fillna(0.0).to_numpy()) - 1.0)
        pead_5d_ex = float(np.prod(1.0 + stock.iloc[i_post + 1:i_post + 6]["excess_return"].fillna(0.0).to_numpy()) - 1.0)
        imm_excess = float(post_row["excess_return"])

        npz_i = npz_keys.get((r["symbol"], r["entry_date"].strftime("%Y-%m-%d")), -1)
        if npz_i < 0:
            continue

        pit_f = get_pit_fundamental_features(xbrl_by_sym, r["symbol"], fdate)
        hist_moves = past_abs_moves.get(r["symbol"], [])
        hist_abs_mean = float(np.mean(hist_moves[-4:])) if hist_moves else np.nan
        past_abs_moves.setdefault(r["symbol"], []).append(abs(float(ret_imm)))

        mkt_feats = {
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
            "is_post_session": float(sess == "post"),
            "hist_4q_abs_move": hist_abs_mean,
            "direct_news_7d_count": float(r["direct_news_7d_count"]),
            "direct_news_30d_count": float(r["direct_news_30d_count"]),
            "all_news_7d_count": float(r["all_news_7d_count"]),
            "all_news_30d_count": float(r["all_news_30d_count"]),
        }
        rows.append({
            "symbol": r["symbol"],
            "split": r["split"],
            "npz_i": npz_i,
            "imm_return": float(ret_imm),
            "imm_abs_return": abs(float(ret_imm)),
            "imm_direction": int(ret_imm > 0),
            "imm_excess_direction": int(imm_excess > 0),
            "pead_5d_direction": int(pead_5d > 0),
            "pead_5d_excess_direction": int(pead_5d_ex > 0),
            "pead_10d_direction": int(pead_10d > 0),
            **mkt_feats,
            **pit_f,
        })

    df = pd.DataFrame(rows)
    tr_m = (df["split"] == "train").to_numpy()
    va_m = (df["split"] == "validation").to_numpy()
    te_m = (df["split"] == "test").to_numpy()

    # Big-mover volatility target threshold defined strictly from train median
    med_abs = df.loc[tr_m, "imm_abs_return"].median()
    df["imm_big_mover"] = (df["imm_abs_return"] > med_abs).astype(int)

    mkt_cols = [
        "return_1d", "excess_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
        "excess_mom_5d", "excess_mom_20d", "volatility_5d", "volatility_20d", "volume_ratio_20d",
        "hl_range", "is_post_session", "hist_4q_abs_move",
    ]
    pit_cols = ["pit_eps_yoy_diff", "pit_eps_sue_4q", "pit_rev_yoy_growth", "pit_net_margin", "pit_ni_yoy_diff"]
    news_cnt_cols = ["direct_news_7d_count", "direct_news_30d_count", "all_news_7d_count", "all_news_30d_count"]

    for col in mkt_cols + pit_cols:
        med = df.loc[tr_m, col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(med) else med)

    # Compact sentiment + train-only PCA(8) text features
    n_idx = df["npz_i"].to_numpy()
    sent_all = npz["all_30d_sentiment"][n_idx]
    sent_dir = npz["direct_30d_sentiment"][n_idx]
    sent_dir7 = npz["direct_7d_sentiment"][n_idx]
    has_all = npz["all_30d_has_news"][n_idx][:, None].astype(np.float32)
    has_dir = npz["direct_30d_has_news"][n_idx][:, None].astype(np.float32)
    # polarity = pos - neg (ProsusAI/finbert logits: 0=pos, 1=neg, 2=neu)
    compact_sent = np.hstack([
        sent_all, (sent_all[:, 0] - sent_all[:, 1])[:, None],
        sent_dir, (sent_dir[:, 0] - sent_dir[:, 1])[:, None],
        (sent_dir7[:, 0] - sent_dir7[:, 1])[:, None],
        has_all, has_dir,
        df[news_cnt_cols].to_numpy(dtype=np.float32),
    ])

    emb_dir = npz["direct_30d_finbert_title"][n_idx]
    emb_all = npz["all_30d_finbert_title"][n_idx]
    pca_dir = PCA(n_components=8, random_state=42).fit(emb_dir[tr_m])
    pca_all = PCA(n_components=8, random_state=42).fit(emb_all[tr_m])
    X_pca = np.hstack([pca_dir.transform(emb_dir), pca_all.transform(emb_all)])

    X_mkt = df[mkt_cols].to_numpy(dtype=np.float32)
    X_pit = df[pit_cols].to_numpy(dtype=np.float32)
    X_txt_compact = np.hstack([compact_sent, X_pca]).astype(np.float32)
    X_full_rich = np.hstack([X_mkt, X_pit, X_txt_compact]).astype(np.float32)

    feature_sets = [
        ("Market_Rich", X_mkt),
        ("SEC_PIT_Fundamentals", X_pit),
        ("Market_Plus_SEC_PIT", np.hstack([X_mkt, X_pit])),
        ("Compact_Text_PCA8_Sent", X_txt_compact),
        ("Full_Fusion_Market_SEC_Text", X_full_rich),
    ]

    targets = [
        ("Immediate_Direction", "imm_direction"),
        ("Immediate_Excess_Direction", "imm_excess_direction"),
        ("PEAD_5d_Direction", "pead_5d_direction"),
        ("PEAD_5d_Excess_Direction", "pead_5d_excess_direction"),
        ("PEAD_10d_Direction", "pead_10d_direction"),
        ("Immediate_BigMover_Volatility", "imm_big_mover"),
    ]

    results = []
    for t_label, t_col in targets:
        y = df[t_col].to_numpy(dtype=np.int64)
        for f_label, X in feature_sets:
            # For PEAD targets, also add realized immediate announcement return!
            if t_label.startswith("PEAD") and f_label in {"Market_Rich", "Market_Plus_SEC_PIT", "Full_Fusion_Market_SEC_Text"}:
                X_use = np.hstack([X, df[["imm_return", "imm_abs_return"]].to_numpy(dtype=np.float32)])
            else:
                X_use = X
            p_log, p_gb = eval_logistic_and_gb(X_use[tr_m], y[tr_m], X_use[va_m], y[va_m], X_use[te_m], y[te_m])
            results.append({"target": t_label, "features": f_label, "clf": "Logistic", **compute_metrics(y[te_m], p_log)})
            results.append({"target": t_label, "features": f_label, "clf": "HistGB", **compute_metrics(y[te_m], p_gb)})

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT / "improved_signals_horizons_results.csv", index=False)

    print(f"=== STEP 29: LEAKAGE-FREE ENHANCED SIGNALS & HORIZONS (train={tr_m.sum()}, val={va_m.sum()}, test={te_m.sum()}) ===")
    for t_label, _ in targets:
        print(f"\n--- TARGET: {t_label} ---")
        sub = res_df[res_df["target"] == t_label].sort_values("roc_auc", ascending=False)
        print(sub[["features", "clf", "accuracy", "balanced_accuracy", "f1", "roc_auc", "mcc"]].to_string(index=False))


if __name__ == "__main__":
    main()
