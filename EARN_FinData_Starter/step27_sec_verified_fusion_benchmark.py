from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parent
S38 = ROOT / "outputs" / "step22"
S40 = ROOT / "outputs" / "step24"
S42 = ROOT / "outputs" / "step26"
OUT = ROOT / "outputs" / "step27"
OUT.mkdir(parents=True, exist_ok=True)

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
MARKET_TAB_COLS = [
    "return_1d",
    "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
    "volatility_3d", "volatility_5d", "volatility_10d", "volatility_20d",
    "volume_ratio_20d",
]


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


def bootstrap_auc(y_true, probs, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], probs[idx]))
    aucs = np.array(aucs)
    p = float(min(1.0, 2.0 * min((aucs <= 0.5).mean(), (aucs >= 0.5).mean())))
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), p


def fit_tuned_logistic(X_tr, y_tr, X_va, y_va, X_te):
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
    return best_pipe.predict_proba(X_te)[:, 1]


def main():
    audit = pd.read_csv(S42 / "sec_verified_earnings_audit.csv")
    prices = pd.read_csv(S38 / "news_universe_prices_clean.csv", low_memory=False)
    npz = np.load(S40 / "multibackbone_event_features.npz", allow_pickle=True)

    audit["event_date"] = pd.to_datetime(audit["event_date"])
    audit["entry_date"] = pd.to_datetime(audit["entry_date"])
    audit["sec_filing_date"] = pd.to_datetime(audit["sec_filing_date"], errors="coerce")
    prices["date"] = pd.to_datetime(prices["date"])

    # Compute rolling market features on prices if needed for immediate reaction entry
    prices = prices.sort_values(["symbol", "date"]).copy()
    g = prices.groupby("symbol")
    prices["return_1d"] = prices["split_corrected_return"]
    for w in [3, 5, 10, 20]:
        prices[f"momentum_{w}d"] = g["split_corrected_return"].transform(
            lambda s: (1.0 + s).rolling(w, min_periods=w).apply(np.prod, raw=True) - 1.0
        )
        prices[f"volatility_{w}d"] = g["split_corrected_return"].transform(
            lambda s: s.rolling(w, min_periods=w).std()
        )
    vol_ma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    prices["volume_ratio_20d"] = prices["volume"] / vol_ma20.replace(0, np.nan)

    stock_data = {
        sym: grp.sort_values("date").reset_index(drop=True)
        for sym, grp in prices.groupby("symbol")
    }

    # Build SEC-timed immediate reaction targets:
    # pre (<09:30 ET on fdate): pre_close = last trading close < fdate, react_close = first trading close >= fdate
    # post (>=16:00 ET on fdate): pre_close = last trading close <= fdate, react_close = first trading close > fdate
    imm_rows = []
    for idx, r in audit.iterrows():
        sess = r["sec_release_session"]
        fdate = r["sec_filing_date"]
        if sess not in {"pre", "post"} or pd.isna(fdate):
            continue
        stock = stock_data.get(r["symbol"])
        if stock is None:
            continue
        if sess == "pre":
            pre_candidates = stock.index[stock["date"] < fdate]
            post_candidates = stock.index[stock["date"] >= fdate]
        else:
            pre_candidates = stock.index[stock["date"] <= fdate]
            post_candidates = stock.index[stock["date"] > fdate]
        if len(pre_candidates) == 0 or len(post_candidates) == 0:
            continue
        i_pre = int(pre_candidates[-1])
        i_post = int(post_candidates[0])
        if i_post != i_pre + 1:
            continue
        pre_row = stock.iloc[i_pre]
        post_row = stock.iloc[i_post]
        if (post_row["date"] - pre_row["date"]).days > 5:
            continue
        ret = post_row["split_corrected_return"]
        if pd.isna(ret) or abs(ret) > 0.30:
            continue
        feat_vals = {c: pre_row[c] for c in MARKET_TAB_COLS}
        if any(pd.isna(feat_vals[c]) for c in MARKET_TAB_COLS if c != "volume_ratio_20d"):
            continue
        imm_rows.append({
            "orig_idx": idx,
            "symbol": r["symbol"],
            "sec_filing_date": fdate,
            "sec_release_session": sess,
            "pre_close_date": pre_row["date"],
            "react_close_date": post_row["date"],
            "imm_return": float(ret),
            "imm_direction": int(ret > 0),
            "split": r["split"],
            "sec_gaap_diluted_eps": r["sec_gaap_diluted_eps"],
            "actual_eps": r["actual_eps"],
            "expected_eps": r["expected_eps"],
            **feat_vals,
        })

    imm_df = pd.DataFrame(imm_rows)
    tr_med = imm_df.loc[imm_df["split"] == "train", "volume_ratio_20d"].median()
    imm_df["volume_ratio_20d"] = imm_df["volume_ratio_20d"].fillna(tr_med)
    imm_df.to_csv(OUT / "sec_timed_immediate_reaction_events.csv", index=False)

    # Align pre-loaded Step 24 features (note: valid_seq filtered in step24; use matching index mapping)
    # Build lookup by (symbol, entry_date) from npz
    npz_keys = {
        (str(s), str(d)): i
        for i, (s, d) in enumerate(zip(npz["symbols"], npz["entry_dates"]))
    }

    # 1. Evaluate SEC-Timed Immediate Reaction (Market vs Text vs Fusion)
    matched_idx = [
        npz_keys.get((r["symbol"], audit.loc[r["orig_idx"], "entry_date"].strftime("%Y-%m-%d")), -1)
        for _, r in imm_df.iterrows()
    ]
    imm_df["npz_i"] = matched_idx
    imm_valid = imm_df[imm_df["npz_i"] >= 0].reset_index(drop=True)
    n_idx = imm_valid["npz_i"].to_numpy()

    X_mkt_imm = imm_valid[MARKET_TAB_COLS].to_numpy(dtype=np.float32)
    y_imm = imm_valid["imm_direction"].to_numpy(dtype=np.int64)
    sp_imm = imm_valid["split"].to_numpy()
    tr_m, va_m, te_m = sp_imm == "train", sp_imm == "validation", sp_imm == "test"

    pm_imm = fit_tuned_logistic(X_mkt_imm[tr_m], y_imm[tr_m], X_mkt_imm[va_m], y_imm[va_m], X_mkt_imm[te_m])
    res_rows = []
    b_m, lo_m, hi_m, pv_m = bootstrap_auc(y_imm[te_m], pm_imm)
    res_rows.append({"target": "SEC_Immediate_Reaction", "model": "Market_Logistic", "news_filter": "none", **compute_metrics(y_imm[te_m], pm_imm), "ci_lower": lo_m, "ci_upper": hi_m, "p_vs_0_5": pv_m})

    # Exploratory: SEC GAAP EPS surprise vs Kaggle EPS surprise on immediate reaction
    # Note: Actual EPS is only known AFTER release, so this checks market price alignment!
    for nf in ["all_30d", "direct_30d"]:
        has_n = npz[f"{nf}_has_news"][n_idx]
        X_txt = np.hstack([npz[f"{nf}_finbert_title"][n_idx], has_n[:, None].astype(np.float32)])
        pt_imm = fit_tuned_logistic(X_txt[tr_m], y_imm[tr_m], X_txt[va_m], y_imm[va_m], X_txt[te_m])
        pf_imm = 0.5 * pm_imm + 0.5 * pt_imm
        for mname, pr in [(f"Text_FinBERT", pt_imm), (f"LateFusion_Equal", pf_imm)]:
            _, lo, hi, pv = bootstrap_auc(y_imm[te_m], pr)
            res_rows.append({"target": "SEC_Immediate_Reaction", "model": mname, "news_filter": nf, **compute_metrics(y_imm[te_m], pr), "ci_lower": lo, "ci_upper": hi, "p_vs_0_5": pv})

    # 2. Evaluate Post-Announcement Drift (t+1 -> t+2) restricted strictly to SEC-Timing-Verified subset (1,792 events)
    audit_sec = audit[audit["sec_timing_safe_for_entry"] == True].copy()
    audit_sec["npz_i"] = [
        npz_keys.get((r["symbol"], r["entry_date"].strftime("%Y-%m-%d")), -1)
        for _, r in audit_sec.iterrows()
    ]
    audit_sec = audit_sec[audit_sec["npz_i"] >= 0].reset_index(drop=True)
    for col in MARKET_TAB_COLS:
        med = audit_sec.loc[audit_sec["split"] == "train", col].median()
        audit_sec[col] = audit_sec[col].fillna(med)

    s_idx = audit_sec["npz_i"].to_numpy()
    X_mkt_sec = audit_sec[MARKET_TAB_COLS].to_numpy(dtype=np.float32)
    y_sec = audit_sec["post_event_direction"].to_numpy(dtype=np.int64)
    sp_sec = audit_sec["split"].to_numpy()
    tr_s, va_s, te_s = sp_sec == "train", sp_sec == "validation", sp_sec == "test"

    pm_sec = fit_tuned_logistic(X_mkt_sec[tr_s], y_sec[tr_s], X_mkt_sec[va_s], y_sec[va_s], X_mkt_sec[te_s])
    _, lo_s, hi_s, pv_s = bootstrap_auc(y_sec[te_s], pm_sec)
    res_rows.append({"target": "SEC_Verified_Drift_t1_t2", "model": "Market_Logistic", "news_filter": "none", **compute_metrics(y_sec[te_s], pm_sec), "ci_lower": lo_s, "ci_upper": hi_s, "p_vs_0_5": pv_s})

    for nf in ["all_30d", "direct_30d"]:
        has_n = npz[f"{nf}_has_news"][s_idx]
        X_txt = np.hstack([npz[f"{nf}_finbert_title"][s_idx], has_n[:, None].astype(np.float32)])
        pt_sec = fit_tuned_logistic(X_txt[tr_s], y_sec[tr_s], X_txt[va_s], y_sec[va_s], X_txt[te_s])
        pf_sec = 0.5 * pm_sec + 0.5 * pt_sec
        for mname, pr in [("Text_FinBERT", pt_sec), ("LateFusion_Equal", pf_sec)]:
            _, lo, hi, pv = bootstrap_auc(y_sec[te_s], pr)
            res_rows.append({"target": "SEC_Verified_Drift_t1_t2", "model": mname, "news_filter": nf, **compute_metrics(y_sec[te_s], pr), "ci_lower": lo, "ci_upper": hi, "p_vs_0_5": pv})

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(OUT / "sec_verified_benchmark_results.csv", index=False)

    # Also save SEC GAAP vs Kaggle divergence summary CSV
    has_both = audit[audit["sec_gaap_diluted_eps"].notna() & audit["actual_eps"].notna()].copy()
    has_both["abs_diff"] = (has_both["sec_gaap_diluted_eps"] - has_both["actual_eps"]).abs()
    has_both["ratio"] = np.where(has_both["actual_eps"].abs() > 0.05, has_both["sec_gaap_diluted_eps"] / has_both["actual_eps"], np.nan)
    exact = has_both["abs_diff"] <= 0.02
    split_like = has_both["ratio"].apply(lambda r: pd.notna(r) and any(np.isclose(r, m, rtol=0.08) for m in [2, 3, 4, 5, 7, 10, 15, 20, 28]))
    gaap_sum = pd.DataFrame([
        {"category": "Exact Match (<= $0.02)", "count": int(exact.sum()), "pct": round(100.0 * exact.mean(), 2)},
        {"category": "Split-Ratio Restatement", "count": int((~exact & split_like).sum()), "pct": round(100.0 * (~exact & split_like).mean(), 2)},
        {"category": "Non-GAAP / Basis Divergence", "count": int((~exact & ~split_like).sum()), "pct": round(100.0 * (~exact & ~split_like).mean(), 2)},
    ])
    gaap_sum.to_csv(OUT / "sec_gaap_divergence_summary.csv", index=False)

    print("=== STEP 27: SEC-VERIFIED BENCHMARK (IMMEDIATE REACTION & DRIFT) ===")
    print("Immediate reaction events:", len(imm_valid), "| splits:", imm_valid["split"].value_counts().to_dict())
    print("SEC-verified drift events:", len(audit_sec), "| splits:", audit_sec["split"].value_counts().to_dict())
    print("\n" + res_df.to_string(index=False))
    print("\n=== SEC GAAP DILUTED vs KAGGLE ACTUAL EPS (n=1201) ===")
    print(gaap_sum.to_string(index=False))


if __name__ == "__main__":
    main()
