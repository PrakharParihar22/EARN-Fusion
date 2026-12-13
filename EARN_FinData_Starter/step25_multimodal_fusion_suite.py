import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
)

ROOT = Path(__file__).resolve().parent
S39 = ROOT / "outputs" / "step23"
S40 = ROOT / "outputs" / "step24"
OUT = ROOT / "outputs" / "step25"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
MARKET_TAB_COLS = [
    "return_1d",
    "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
    "volatility_3d", "volatility_5d", "volatility_10d", "volatility_20d",
    "volume_ratio_20d",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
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


def bootstrap_auc_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, probs[idx]))
    aucs = np.array(aucs)
    p_vs_half = float(2.0 * min((aucs <= 0.5).mean(), (aucs >= 0.5).mean()))
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), min(1.0, p_vs_half)


def fit_tuned_logistic(X_tr, y_tr, X_val, y_val, X_te):
    best_c, best_auc, best_pipe = C_GRID[0], -1.0, None
    for c in C_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_c = c
            best_pipe = pipe
    return (
        best_pipe.predict_proba(X_tr)[:, 1],
        best_pipe.predict_proba(X_val)[:, 1],
        best_pipe.predict_proba(X_te)[:, 1],
        best_c,
        best_pipe,
    )


class MarketLSTM(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_seq):
        _, (h, _) = self.lstm(x_seq)
        return self.head(h[-1]).squeeze(1)


class DeepFusionNet(nn.Module):
    def __init__(self, seq_dim: int, text_dim: int, hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(seq_dim, hidden, batch_first=True)
        self.mkt_proj = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.LayerNorm(32), nn.Dropout(dropout))
        self.txt_proj = nn.Sequential(nn.Linear(text_dim, 64), nn.ReLU(), nn.LayerNorm(64), nn.Dropout(dropout),
                                      nn.Linear(64, 32), nn.ReLU(), nn.LayerNorm(32))
        self.gate = nn.Sequential(nn.Linear(64, 32), nn.Sigmoid())
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 1))

    def forward(self, x_seq, x_txt):
        _, (h, _) = self.lstm(x_seq)
        m = self.mkt_proj(h[-1])
        t = self.txt_proj(x_txt)
        g = self.gate(torch.cat([m, t], dim=1))
        fused = g * m + (1.0 - g) * t
        return self.head(fused).squeeze(1)


def standardize_3d(X_tr, X_val, X_te):
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    return (X_tr - mean) / std, (X_val - mean) / std, (X_te - mean) / std


def standardize_2d(X_tr, X_val, X_te):
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-6
    return (X_tr - mean) / std, (X_val - mean) / std, (X_te - mean) / std


def train_torch_classifier(model, tr_tensors, val_tensors, te_tensors, y_tr, y_val, seed: int, epochs: int = 40):
    set_seed(seed)
    pos_cnt = max(1, int((y_tr == 1).sum()))
    neg_cnt = max(1, int((y_tr == 0).sum()))
    pos_weight = torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    ds = TensorDataset(*tr_tensors, torch.tensor(y_tr, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    best_auc, best_state = -1.0, None
    patience_left = 8
    for _ in range(epochs):
        model.train()
        for batch in dl:
            *xs, yb = batch
            opt.zero_grad()
            logits = model(*xs)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(*val_tensors)).numpy()
        val_auc = roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0.5
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_left = 8
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_tr = torch.sigmoid(model(*tr_tensors)).numpy()
        p_val = torch.sigmoid(model(*val_tensors)).numpy()
        p_te = torch.sigmoid(model(*te_tensors)).numpy()
    return p_tr, p_val, p_te


def run_rolling_cv(X_tab, X_txt, y, dates, has_news_mask, n_folds: int = 5):
    order = np.argsort(dates)
    X_tab, X_txt, y, dates, has_news_mask = (
        X_tab[order], X_txt[order], y[order], dates[order], has_news_mask[order]
    )
    n = len(y)
    start = int(n * 0.45)
    fold_size = max(15, (n - start) // n_folds)
    preds = {"Market": [], "Text": [], "LateFusion": []}
    ys = []
    for f in range(n_folds):
        te_start = start + f * fold_size
        te_end = n if f == n_folds - 1 else min(n, te_start + fold_size)
        if te_start >= n or te_end <= te_start:
            continue
        tr_end = int(te_start * 0.80)
        val_start = tr_end
        if tr_end < 20 or te_start - val_start < 10:
            continue

        X_m_tr, y_tr = X_tab[:tr_end], y[:tr_end]
        X_m_val, y_val = X_tab[val_start:te_start], y[val_start:te_start]
        X_m_te, y_te = X_tab[te_start:te_end], y[te_start:te_end]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue

        _, pm_v, pm_t, _, _ = fit_tuned_logistic(X_m_tr, y_tr, X_m_val, y_val, X_m_te)

        # Text with missingness indicator
        txt_tr = np.hstack([X_txt[:tr_end], has_news_mask[:tr_end, None].astype(float)])
        txt_val = np.hstack([X_txt[val_start:te_start], has_news_mask[val_start:te_start, None].astype(float)])
        txt_te = np.hstack([X_txt[te_start:te_end], has_news_mask[te_start:te_end, None].astype(float)])
        _, pt_v, pt_t, _, _ = fit_tuned_logistic(txt_tr, y_tr, txt_val, y_val, txt_te)

        pf_t = 0.5 * pm_t + 0.5 * pt_t
        preds["Market"].append(pm_t)
        preds["Text"].append(pt_t)
        preds["LateFusion"].append(pf_t)
        ys.append(y_te)

    y_all = np.concatenate(ys)
    rows = []
    for name, plist in preds.items():
        p_all = np.concatenate(plist)
        m = compute_metrics(y_all, p_all)
        b_mean, ci_lo, ci_hi, p_val = bootstrap_auc_ci(y_all, p_all, n_boot=2000, seed=42)
        rows.append({
            "model": name,
            **m,
            "bootstrap_mean_auc": b_mean,
            "ci_95_lower": ci_lo,
            "ci_95_upper": ci_hi,
            "p_vs_0_5": p_val,
        })
    return pd.DataFrame(rows)


def main():
    events = pd.read_csv(S39 / "audited_news_aligned_events.csv")
    npz = np.load(S40 / "multibackbone_event_features.npz", allow_pickle=True)

    events["entry_date"] = pd.to_datetime(events["entry_date"])
    valid_mask = npz["valid_seq"].astype(bool)
    # Impute rare NaN volume_ratio_20d using training median only
    tr_raw = events["split"] == "train"
    for col in MARKET_TAB_COLS:
        med = events.loc[tr_raw, col].median()
        events[col] = events[col].fillna(med)

    events = events[valid_mask].reset_index(drop=True)
    y = npz["y"][valid_mask]
    splits = npz["splits"][valid_mask]
    X_seq_all = npz["X_market_seq"][valid_mask]
    X_tab_all = events[MARKET_TAB_COLS].to_numpy(dtype=np.float32)

    tr_m = splits == "train"
    val_m = splits == "validation"
    te_m = splits == "test"

    results = []
    seed_rows = []

    # 1. Market-Only Tabular Logistic
    p_tr, p_val, p_te, best_c, _ = fit_tuned_logistic(
        X_tab_all[tr_m], y[tr_m], X_tab_all[val_m], y[val_m], X_tab_all[te_m]
    )
    for sp_name, yt, pr in [("train", y[tr_m], p_tr), ("validation", y[val_m], p_val), ("test", y[te_m], p_te)]:
        results.append({"regime": "full_universe", "model": "Market_Logistic", "backbone": "tabular", "news_filter": "none", "split": sp_name, **compute_metrics(yt, pr)})

    # 2. Multi-seed Market LSTM & Deep Fusion (FinBERT 30d All vs Direct)
    X_seq_tr, X_seq_val, X_seq_te = standardize_3d(X_seq_all[tr_m], X_seq_all[val_m], X_seq_all[te_m])
    for seed in SEEDS:
        lstm = MarketLSTM(in_dim=X_seq_all.shape[2])
        _, pv, pt = train_torch_classifier(
            lstm,
            (torch.tensor(X_seq_tr),),
            (torch.tensor(X_seq_val),),
            (torch.tensor(X_seq_te),),
            y[tr_m], y[val_m], seed=seed,
        )
        seed_rows.append({"regime": "full_universe", "model": "Market_LSTM", "backbone": "sequence", "news_filter": "none", "seed": seed, **compute_metrics(y[te_m], pt)})

    for nf in ["all_30d", "relevant_30d", "direct_30d"]:
        has_n = npz[f"{nf}_has_news"][valid_mask]
        X_txt_raw = npz[f"{nf}_finbert_title"][valid_mask]
        X_txt_aug = np.hstack([X_txt_raw, has_n[:, None].astype(np.float32)])
        Xt_tr, Xt_val, Xt_te = standardize_2d(X_txt_aug[tr_m], X_txt_aug[val_m], X_txt_aug[te_m])

        for seed in SEEDS:
            df_net = DeepFusionNet(seq_dim=X_seq_all.shape[2], text_dim=X_txt_aug.shape[1])
            _, pv, pt = train_torch_classifier(
                df_net,
                (torch.tensor(X_seq_tr), torch.tensor(Xt_tr)),
                (torch.tensor(X_seq_val), torch.tensor(Xt_val)),
                (torch.tensor(X_seq_te), torch.tensor(Xt_te)),
                y[tr_m], y[val_m], seed=seed,
            )
            seed_rows.append({"regime": "full_universe", "model": "DeepFusion_LSTM_FinBERT", "backbone": "finbert_title", "news_filter": nf, "seed": seed, **compute_metrics(y[te_m], pt)})

    # 3. Multi-backbone & Relevance Filter Ablations on Full Universe & 2017-2020 News Window
    in_2017_2020 = ((events["entry_date"] >= "2017-01-01") & (events["entry_date"] <= "2020-12-31")).to_numpy()
    w_tr = tr_m & in_2017_2020
    w_val = val_m & in_2017_2020
    w_te = te_m & in_2017_2020

    # Market baseline on 2017-2020 window
    _, wm_val, wm_te, _, _ = fit_tuned_logistic(X_tab_all[w_tr], y[w_tr], X_tab_all[w_val], y[w_val], X_tab_all[w_te])
    results.append({"regime": "news_window_2017_2020", "model": "Market_Logistic", "backbone": "tabular", "news_filter": "none", "split": "test", **compute_metrics(y[w_te], wm_te)})

    backbones = ["finbert_title", "distilbert_title", "minilm_title", "finbert_lead", "sentiment"]
    for nf in ["all_30d", "relevant_30d", "direct_30d", "all_7d", "direct_7d"]:
        has_n = npz[f"{nf}_has_news"][valid_mask]
        for b in backbones:
            mat = npz[f"{nf}_{b}"][valid_mask]
            X_aug = np.hstack([mat, has_n[:, None].astype(np.float32)])

            # Full universe logistic Text + LateFusion
            _, pt_val, pt_te, _, text_pipe = fit_tuned_logistic(X_aug[tr_m], y[tr_m], X_aug[val_m], y[val_m], X_aug[te_m])
            pf_te = 0.5 * p_te + 0.5 * pt_te
            results.append({"regime": "full_universe", "model": "Text_Logistic", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[te_m], pt_te)})
            results.append({"regime": "full_universe", "model": "LateFusion_Equal", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[te_m], pf_te)})

            # 2017-2020 window logistic Text + LateFusion
            _, wt_val, wt_te, _, _ = fit_tuned_logistic(X_aug[w_tr], y[w_tr], X_aug[w_val], y[w_val], X_aug[w_te])
            wf_te = 0.5 * wm_te + 0.5 * wt_te
            results.append({"regime": "news_window_2017_2020", "model": "Text_Logistic", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[w_te], wt_te)})
            results.append({"regime": "news_window_2017_2020", "model": "LateFusion_Equal", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[w_te], wf_te)})

            # Subset where news actually exists in test
            te_has = w_te & has_n
            if te_has.sum() >= 10 and len(np.unique(y[te_has])) > 1:
                results.append({"regime": "covered_events_only", "model": "Market_Logistic", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[te_has], wm_te[has_n[w_te]])})
                results.append({"regime": "covered_events_only", "model": "Text_Logistic", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[te_has], wt_te[has_n[w_te]])})
                results.append({"regime": "covered_events_only", "model": "LateFusion_Equal", "backbone": b, "news_filter": nf, "split": "test", **compute_metrics(y[te_has], wf_te[has_n[w_te]])})

    # 4. Exploratory EPS-Surprise Sensitivity Ablation (explicitly unverified Kaggle eps_est)
    eps_clean = events["eps_surprise_abs"].notna().to_numpy()
    eps_feat = events["eps_surprise_abs"].fillna(0.0).to_numpy(dtype=np.float32)[:, None]
    eps_sign = np.sign(eps_feat)
    X_mkt_eps = np.hstack([X_tab_all, eps_feat, eps_sign, eps_clean[:, None].astype(np.float32)])
    _, peps_val, peps_te, _, _ = fit_tuned_logistic(X_mkt_eps[tr_m], y[tr_m], X_mkt_eps[val_m], y[val_m], X_mkt_eps[te_m])
    results.append({"regime": "full_universe_exploratory_eps", "model": "Market_Plus_UnverifiedEPS", "backbone": "tabular+eps", "news_filter": "none", "split": "test", **compute_metrics(y[te_m], peps_te)})

    # 5. Rolling Temporal Cross-Validation + Bootstrap CIs on 2017-2020 window (Direct vs All 30d FinBERT)
    rolling_tables = []
    dates_win = events.loc[in_2017_2020, "entry_date"].to_numpy()
    for nf in ["all_30d", "direct_30d"]:
        has_n_w = npz[f"{nf}_has_news"][valid_mask][in_2017_2020]
        X_txt_w = npz[f"{nf}_finbert_title"][valid_mask][in_2017_2020]
        rt = run_rolling_cv(X_tab_all[in_2017_2020], X_txt_w, y[in_2017_2020], dates_win, has_n_w, n_folds=5)
        rt["news_filter"] = nf
        rolling_tables.append(rt)

    # 6. Counterfactual News Controls on Covered Test Events (Direct 30d FinBERT)
    has_dir30 = npz["direct_30d_has_news"][valid_mask]
    X_dir30 = np.hstack([npz["direct_30d_finbert_title"][valid_mask], has_dir30[:, None].astype(np.float32)])
    _, _, _, _, dir_pipe = fit_tuned_logistic(X_dir30[w_tr], y[w_tr], X_dir30[w_val], y[w_val], X_dir30[w_te])
    cov_te = w_te & has_dir30
    X_cov = X_dir30[cov_te]
    p_orig = dir_pipe.predict_proba(X_cov)[:, 1]
    pred_orig = (p_orig >= 0.5).astype(int)

    # Control 1: Zero/NoNews ablation
    X_nonews = np.zeros_like(X_cov)
    p_nonews = dir_pipe.predict_proba(X_nonews)[:, 1]
    # Control 2: Shuffled news across covered test events
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_cov))
    p_shuf = dir_pipe.predict_proba(X_cov[perm])[:, 1]
    # Control 3: Irrelevant-only news replacement (mean of all_30d vs direct_30d)
    X_all30_cov = np.hstack([npz["all_30d_finbert_title"][valid_mask][cov_te], has_dir30[cov_te, None].astype(np.float32)])
    p_unfiltered = dir_pipe.predict_proba(X_all30_cov)[:, 1]

    cf_rows = []
    for cname, p_cf in [("NoNews_Zero", p_nonews), ("Shuffled_OtherEvent", p_shuf), ("Unfiltered_All30d_Replacement", p_unfiltered)]:
        delta = np.abs(p_cf - p_orig)
        flips = ((p_cf >= 0.5).astype(int) != pred_orig).mean()
        cf_rows.append({
            "control": cname,
            "n_covered_test_events": int(len(X_cov)),
            "mean_abs_delta": float(delta.mean()),
            "median_abs_delta": float(np.median(delta)),
            "p95_abs_delta": float(np.percentile(delta, 95)),
            "flip_rate": float(flips),
        })

    res_df = pd.DataFrame(results)
    seed_df = pd.DataFrame(seed_rows)
    roll_df = pd.concat(rolling_tables, ignore_index=True)
    cf_df = pd.DataFrame(cf_rows)

    res_df.to_csv(OUT / "fusion_ablation_results.csv", index=False)
    seed_df.to_csv(OUT / "multiseed_deep_fusion_results.csv", index=False)
    roll_df.to_csv(OUT / "rolling_cv_bootstrap_results.csv", index=False)
    cf_df.to_csv(OUT / "earn_news_counterfactual_controls.csv", index=False)

    print("\n=== STEP 25: MULTIMODAL FUSION SUMMARY (2017-2020 NEWS WINDOW & COVERED SUBSETS) ===")
    sub_print = res_df[res_df["split"] == "test"].sort_values(["regime", "roc_auc"], ascending=[True, False])
    print(sub_print.head(25).to_string(index=False))
    print("\n=== MULTI-SEED DEEP MODELS (5 SEEDS, FULL UNIVERSE TEST) ===")
    print(seed_df.groupby(["model", "news_filter"])[["accuracy", "balanced_accuracy", "f1", "roc_auc", "mcc"]].agg(["mean", "std"]).to_string())
    print("\n=== ROLLING TEMPORAL CV + BOOTSTRAP CIs (2017-2020) ===")
    print(roll_df.to_string(index=False))
    print("\n=== EARN NEWS COUNTERFACTUAL CONTROLS (COVERED DIRECT-30D TEST) ===")
    print(cf_df.to_string(index=False))


if __name__ == "__main__":
    main()
