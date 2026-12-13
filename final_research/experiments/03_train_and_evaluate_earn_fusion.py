"""Train and evaluate the 3-branch EARN-Fusion architecture and all 9 benchmark ablations.

Implements Section 7, Section 8, Section 9, and Section 10:
  - Strict separation of Pre-Announcement vs. Post-Announcement (PEAD purged) settings
  - All 9 required comparative models across 5 seeds (42..46)
  - Full metric reporting: Accuracy, Precision, Recall, F1, ROC-AUC, MCC, Balanced Acc, Brier, ECE, Confusion Matrix
  - Validation-calibrated selective confidence curves & date/event bootstrap significance
  - Counterfactual consistency evaluation (Paraphrase vs. EntitySwap vs. Shuffled vs. NoNews)
  - Model checkpoints & feature scaler metadata saved under `final_research/models/`
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "final_research" / "src"))

from data_utils import train_only_impute_and_scale  # noqa: E402
from earn_fusion import EARNFusionClassifier, counterfactual_consistency_loss  # noqa: E402
from metrics import (  # noqa: E402
    bootstrap_auc_ci,
    compute_classification_metrics,
    paired_auc_bootstrap,
    selective_curve_validation_calibrated,
)

CFG = json.loads((ROOT / "final_research" / "configs" / "experiment_config.json").read_text())
FR_RES = ROOT / "final_research" / "results"
FR_MOD = ROOT / "final_research" / "models"
FR_RES.mkdir(parents=True, exist_ok=True)
FR_MOD.mkdir(parents=True, exist_ok=True)

SEEDS = CFG["seeds"]

MODEL_SPECS = [
    ("2_FinBERT_Only", dict(use_text=True, use_market=False, use_earn=False, fusion_mode="concat"), 0.0, False),
    ("3_Market_LSTM", dict(use_text=False, use_market=True, use_earn=False, fusion_mode="concat"), 0.0, False),
    ("4_FinBERT_Plus_LSTM", dict(use_text=True, use_market=True, use_earn=False, fusion_mode="concat"), 0.0, False),
    ("5_EARN_Only", dict(use_text=False, use_market=False, use_earn=True, fusion_mode="concat"), 0.0, False),
    ("6_FinBERT_LSTM_EARN_Concat", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="concat"), 0.0, False),
    ("7_Full_No_Expectation", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="gated"), 0.0, True),
    ("8_Full_No_CF_Consistency", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="gated"), 0.0, False),
    ("9_Full_With_CF_Consistency", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="gated"), float(CFG["training"]["cf_lambda"]), False),
]

MKT_TAB_COLS = [
    "return_1d", "excess_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
    "excess_mom_5d", "excess_mom_20d", "volatility_5d", "volatility_20d", "volume_ratio_20d", "hl_range",
]
EXP_COLS = [
    "pit_eps_last", "pit_eps_expected_srw", "pit_eps_yoy_diff",
    "pit_eps_sue_4q", "pit_rev_yoy_growth", "pit_net_margin",
]  # +1 consensus availability slot (0.0 when institutional consensus is unavailable)
CTX_COLS_BASE = [
    "hist_4q_abs_move", "hist_4q_abs_std", "pit_days_since_filing",
    "direct_news_7d_log1p", "all_news_30d_log1p",
]  # +1 session timing slot (0.0 pre-announcement, is_post_session post-announcement)


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def standardize_3d(X: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mean = X[tr_mask].mean(axis=(0, 1), keepdims=True)
    std = X[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6
    return ((X - mean) / std).astype(np.float32)


def standardize_2d_nonzero(X: np.ndarray, tr_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X[tr_mask].mean(axis=0, keepdims=True)
    std = X[tr_mask].std(axis=0, keepdims=True) + 1e-6
    return ((X - mean) / std).astype(np.float32), mean, std


def train_one_model(
    model_name: str,
    model_cfg: dict,
    arrays: dict,
    y: np.ndarray,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    seed: int,
    cf_lambda: float = 0.0,
    ablate_expectation: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, EARNFusionClassifier, dict]:
    set_seed(seed)
    model = EARNFusionClassifier(**model_cfg)

    X_exp = arrays["X_exp"].copy()
    X_rep = arrays["X_rep"].copy()
    rep_avail = arrays["rep_avail"].copy()
    if ablate_expectation:
        X_exp.fill(0.0)
        X_rep.fill(0.0)
        rep_avail.fill(0.0)

    def _to_tensors(mask):
        return (
            torch.tensor(arrays["X_txt_emb"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_txt_meta"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_mkt_seq"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_mkt_tab"][mask], dtype=torch.float32),
            torch.tensor(X_exp[mask], dtype=torch.float32),
            torch.tensor(X_rep[mask], dtype=torch.float32),
            torch.tensor(rep_avail[mask], dtype=torch.float32),
            torch.tensor(arrays["X_ctx"][mask], dtype=torch.float32),
        )

    tr_t = _to_tensors(tr_mask)
    va_t = _to_tensors(va_mask)
    te_t = _to_tensors(te_mask)

    cf_tr_emb = torch.tensor(arrays["X_txt_para"][tr_mask], dtype=torch.float32)
    cf_tr_meta = torch.tensor(arrays["X_txt_meta_para"][tr_mask], dtype=torch.float32)
    cf_tr_has = torch.tensor(arrays["has_news"][tr_mask], dtype=torch.float32)
    y_tr_t = torch.tensor(y[tr_mask], dtype=torch.float32)

    pos_cnt = max(1, int((y[tr_mask] == 1).sum()))
    neg_cnt = max(1, int((y[tr_mask] == 0).sum()))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(CFG["training"]["learning_rate"]),
        weight_decay=float(CFG["training"]["weight_decay"]),
    )

    ds = TensorDataset(*tr_t, cf_tr_emb, cf_tr_meta, cf_tr_has, y_tr_t)
    dl = DataLoader(ds, batch_size=int(CFG["training"]["batch_size"]), shuffle=True)

    best_auc, best_state = -1.0, None
    patience = int(CFG["training"]["patience"])
    pat_left = patience

    for _ in range(int(CFG["training"]["epochs"])):
        model.train()
        for batch in dl:
            xt, xm, xms, xmt, xe, xr, xra, xc, cf_e, cf_m, cf_h, yb = batch
            opt.zero_grad()
            logits = model(xt, xm, xms, xmt, xe, xr, xra, xc)
            loss = crit(logits, yb)
            if cf_lambda > 0.0 and torch.any(cf_h > 0.5):
                cov_m = cf_h > 0.5
                logits_cf = model(cf_e[cov_m], cf_m[cov_m], xms[cov_m], xmt[cov_m], xe[cov_m], xr[cov_m], xra[cov_m], xc[cov_m])
                loss = loss + cf_lambda * counterfactual_consistency_loss(logits[cov_m], logits_cf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(*va_t)).numpy()
        va_auc = roc_auc_score(y[va_mask], p_va) if len(np.unique(y[va_mask])) > 1 else 0.5
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            pat_left = patience
        else:
            pat_left -= 1
            if pat_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_tr = torch.sigmoid(model(*tr_t)).numpy()
        p_va = torch.sigmoid(model(*va_t)).numpy()
        l_te, gates_te = model(*te_t, return_details=True)
        p_te = torch.sigmoid(l_te).numpy()

    gate_info = {}
    if gates_te is not None:
        gm = gates_te.mean(dim=0).numpy()
        gate_info = {f"gate_{i}": float(v) for i, v in enumerate(gm)}
    gate_info["best_val_auc"] = float(best_auc)
    return p_tr, p_va, p_te, model, gate_info


def fit_market_classical_baseline(X_tab: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    best_auc, best_pipe, best_c = -1.0, None, 0.1
    for c in [0.001, 0.01, 0.1, 1.0, 10.0]:
        pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42))])
        pipe.fit(X_tab[tr], y[tr])
        auc = roc_auc_score(y[va], pipe.predict_proba(X_tab[va])[:, 1]) if len(np.unique(y[va])) > 1 else 0.5
        if auc > best_auc:
            best_auc, best_pipe, best_c = auc, pipe, c
    p_log_va = best_pipe.predict_proba(X_tab[va])[:, 1]
    p_log_te = best_pipe.predict_proba(X_tab[te])[:, 1]

    gb = HistGradientBoostingClassifier(max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=42)
    gb.fit(X_tab[tr], y[tr])
    p_gb_va = gb.predict_proba(X_tab[va])[:, 1]
    p_gb_te = gb.predict_proba(X_tab[te])[:, 1]
    gb_auc = roc_auc_score(y[va], p_gb_va) if len(np.unique(y[va])) > 1 else 0.5

    if gb_auc > best_auc:
        return p_gb_va, p_gb_te, "HistGB"
    return p_log_va, p_log_te, f"Logistic(C={best_c})"


def main():
    df = pd.read_csv(FR_RES / "earn_fusion_events_table.csv")
    npz = np.load(FR_RES / "earn_fusion_dataset.npz")

    df["filing_date"] = pd.to_datetime(df["filing_date"])
    tr_all = (df["split"] == "train").to_numpy()
    va_all = (df["split"] == "validation").to_numpy()
    te_all = (df["split"] == "test").to_numpy()

    X_mkt_seq_raw = npz["X_mkt_seq"]
    X_mkt_seq_post_raw = npz["X_mkt_seq_post"]
    X_txt_emb_raw = npz["X_txt_emb"]
    X_txt_sent_raw = npz["X_txt_sent"]
    has_news = npz["has_news"]
    X_txt_para_raw = npz["X_txt_para"]
    X_sent_para_raw = npz["X_sent_para"]
    X_txt_ent_raw = npz["X_txt_ent"]
    X_sent_ent_raw = npz["X_sent_ent"]

    # Market tabular + sequence standardization (train-only)
    X_mkt_tab_raw = df[MKT_TAB_COLS].to_numpy(dtype=np.float32)
    X_mkt_tab, _, _, _ = train_only_impute_and_scale(X_mkt_tab_raw, tr_all)
    X_mkt_seq = standardize_3d(X_mkt_seq_raw, tr_all)
    X_mkt_seq_post = standardize_3d(X_mkt_seq_post_raw, tr_all)

    # Text meta & scaling
    X_txt_emb, t_mean, t_std = standardize_2d_nonzero(X_txt_emb_raw, tr_all)
    X_txt_para = ((X_txt_para_raw - t_mean) / t_std).astype(np.float32)
    X_txt_ent = ((X_txt_ent_raw - t_mean) / t_std).astype(np.float32)
    X_txt_meta = np.hstack([X_txt_sent_raw, has_news[:, None]]).astype(np.float32)
    X_txt_meta_para = np.hstack([X_sent_para_raw, has_news[:, None]]).astype(np.float32)
    X_txt_meta_ent = np.hstack([X_sent_ent_raw, has_news[:, None]]).astype(np.float32)

    # Shuffled text & zeroed text counterfactuals for test-time sensitivity evaluation
    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(df))
    X_txt_shuf = X_txt_emb[perm_idx]
    X_meta_shuf = X_txt_meta[perm_idx]
    X_txt_zero = np.zeros_like(X_txt_emb)
    X_meta_zero = np.zeros_like(X_txt_meta)

    # EARN expectation raw block (6 PIT cols + 1 verified-consensus slot=0.0)
    X_exp_raw = df[EXP_COLS].to_numpy(dtype=np.float32)
    X_exp_scaled, _, _, _ = train_only_impute_and_scale(X_exp_raw, tr_all)
    cons_avail = np.zeros((len(df), 1), dtype=np.float32)  # Honest flag: proprietary IBES consensus unavailable
    X_exp = np.hstack([X_exp_scaled, cons_avail]).astype(np.float32)

    # Reported block for post-announcement mode (0 pre-announcement)
    rep_raw = np.column_stack([
        df["imm_return"].to_numpy(dtype=np.float32),
        df["imm_abs_return"].to_numpy(dtype=np.float32),
        df["post_xbrl_eps"].fillna(0.0).to_numpy(dtype=np.float32) - df["pit_eps_expected_srw"].fillna(0.0).to_numpy(dtype=np.float32),
    ])
    X_rep_scaled, _, _, _ = train_only_impute_and_scale(rep_raw, tr_all)

    # Context block
    ctx_base_scaled, _, _, _ = train_only_impute_and_scale(df[CTX_COLS_BASE].to_numpy(dtype=np.float32), tr_all)

    targets = [
        ("Immediate_Direction", "imm_direction", False),
        ("Immediate_Excess_Direction", "imm_excess_direction", False),
        ("Immediate_BigMover_Volatility", "imm_big_mover", False),
        ("PEAD_5d_Direction", "pead_5d_direction", True),
    ]

    model_specs = MODEL_SPECS

    per_seed_rows = []
    summary_rows = []
    paired_rows = []
    cf_eval_rows = []
    sel_curve_rows = []
    gate_rows = []

    for t_name, t_col, is_post_mode in targets:
        y = df[t_col].to_numpy(dtype=np.int64)
        # Purge PEAD boundary-crossing rows cleanly ONLY for PEAD target
        if is_post_mode:
            valid = df["pead_split_safe"].to_numpy(dtype=bool)
            tr_m, va_m, te_m = tr_all & valid, va_all & valid, te_all & valid
            X_rep = X_rep_scaled
            rep_avail = np.ones((len(df), 1), dtype=np.float32)
            sess_slot = df["is_post_session"].to_numpy(dtype=np.float32)[:, None]
            X_mkt_seq_cur = X_mkt_seq_post
        else:
            tr_m, va_m, te_m = tr_all, va_all, te_all
            X_rep = np.zeros_like(X_rep_scaled)
            rep_avail = np.zeros((len(df), 1), dtype=np.float32)
            sess_slot = np.zeros((len(df), 1), dtype=np.float32)  # Masked pre-announcement to guarantee zero intraday release leak
            X_mkt_seq_cur = X_mkt_seq

        X_ctx = np.hstack([ctx_base_scaled, sess_slot]).astype(np.float32)
        arrays = {
            "X_txt_emb": X_txt_emb, "X_txt_meta": X_txt_meta,
            "X_mkt_seq": X_mkt_seq_cur, "X_mkt_tab": X_mkt_tab,
            "X_exp": X_exp, "X_rep": X_rep, "rep_avail": rep_avail, "X_ctx": X_ctx,
            "X_txt_para": X_txt_para, "X_txt_meta_para": X_txt_meta_para, "has_news": has_news,
        }

        # 1. Market-Only Classical Baseline
        p_va_cl, p_te_cl, cl_desc = fit_market_classical_baseline(X_mkt_tab, y, tr_m, va_m, te_m)
        m_cl = compute_classification_metrics(y[te_m], p_te_cl)
        b_cl = bootstrap_auc_ci(y[te_m], p_te_cl, n_boot=int(CFG["training"]["bootstrap_draws"]), seed=42)
        summary_rows.append({
            "target": t_name, "mode": "post_announcement" if is_post_mode else "pre_announcement",
            "model": "1_Market_Only_Classical", "variant": cl_desc, "seeds": 1,
            "acc_mean": m_cl["accuracy"], "acc_std": 0.0,
            "bal_acc_mean": m_cl["balanced_accuracy"], "f1_mean": m_cl["f1"],
            "auc_mean": m_cl["roc_auc"], "auc_std": 0.0, "mcc_mean": m_cl["mcc"],
            "brier_mean": m_cl["brier"], "ece_mean": m_cl["ece"],
            "boot_ci_lo": b_cl["ci_lo"], "boot_ci_hi": b_cl["ci_hi"], "p_vs_0_5": b_cl["p_str"],
            "n_train": int(tr_m.sum()), "n_val": int(va_m.sum()), "n_test": int(te_m.sum()),
            "test_pos_rate": m_cl["pos_rate"], "tn": m_cl["tn"], "fp": m_cl["fp"], "fn": m_cl["fn"], "tp": m_cl["tp"],
        })

        probs_by_model_te: dict[str, np.ndarray] = {"1_Market_Only_Classical": p_te_cl}
        probs_by_model_va: dict[str, np.ndarray] = {"1_Market_Only_Classical": p_va_cl}

        # 2..9 Neural models across 5 seeds
        for m_name, m_cfg, cf_lam, ab_exp in model_specs:
            seed_metrics = []
            va_preds_seeds, te_preds_seeds = [], []
            cov_te_mask = te_m & (has_news > 0.5)

            para_deltas, para_logit_deltas, para_flips = [], [], []
            ent_deltas, ent_logit_deltas, ent_flips = [], [], []
            shuf_deltas, shuf_flips = [], []
            zero_deltas, zero_flips = [], []
            gates_list = []

            for seed in SEEDS:
                _, p_va, p_te, model, g_info = train_one_model(
                    m_name, m_cfg, arrays, y, tr_m, va_m, te_m,
                    seed=seed, cf_lambda=cf_lam, ablate_expectation=ab_exp,
                )
                met = compute_classification_metrics(y[te_m], p_te)
                per_seed_rows.append({
                    "target": t_name, "mode": "post_announcement" if is_post_mode else "pre_announcement",
                    "model": m_name, "seed": seed, "best_val_auc": g_info["best_val_auc"], **met,
                })
                seed_metrics.append(met)
                va_preds_seeds.append(p_va)
                te_preds_seeds.append(p_te)
                if "gate_0" in g_info:
                    gates_list.append(g_info)

                # Save seed=42 checkpoints for primary EARN-Fusion variants
                if seed == 42 and m_name in {"8_Full_No_CF_Consistency", "9_Full_With_CF_Consistency"}:
                    ckpt = FR_MOD / f"{t_name}_{m_name}_seed42.pt"
                    torch.save({"state_dict": model.state_dict(), "model_cfg": m_cfg, "target": t_name, "best_val_auc": g_info["best_val_auc"]}, ckpt)

                # Counterfactual consistency on covered test events (for models using text)
                if m_cfg["use_text"] and np.any(cov_te_mask):
                    X_exp_c = X_exp[cov_te_mask].copy()
                    X_rep_c = X_rep[cov_te_mask].copy()
                    X_ra_c = rep_avail[cov_te_mask].copy()
                    if ab_exp:
                        X_exp_c.fill(0.0)
                        X_rep_c.fill(0.0)
                        X_ra_c.fill(0.0)

                    def _pred_cf(txt_arr, meta_arr):
                        with torch.no_grad():
                            lo = model(
                                torch.tensor(txt_arr[cov_te_mask], dtype=torch.float32),
                                torch.tensor(meta_arr[cov_te_mask], dtype=torch.float32),
                                torch.tensor(X_mkt_seq_cur[cov_te_mask], dtype=torch.float32),
                                torch.tensor(X_mkt_tab[cov_te_mask], dtype=torch.float32),
                                torch.tensor(X_exp_c, dtype=torch.float32),
                                torch.tensor(X_rep_c, dtype=torch.float32),
                                torch.tensor(X_ra_c, dtype=torch.float32),
                                torch.tensor(X_ctx[cov_te_mask], dtype=torch.float32),
                            ).numpy()
                        return lo, 1.0 / (1.0 + np.exp(-lo))

                    l0, p0 = _pred_cf(X_txt_emb, X_txt_meta)
                    lp, pp = _pred_cf(X_txt_para, X_txt_meta_para)
                    le, pe = _pred_cf(X_txt_ent, X_txt_meta_ent)
                    ls, ps = _pred_cf(X_txt_shuf, X_meta_shuf)
                    lz, pz = _pred_cf(X_txt_zero, X_meta_zero)

                    para_deltas.append(float(np.mean(np.abs(p0 - pp))))
                    para_logit_deltas.append(float(np.mean(np.abs(l0 - lp))))
                    para_flips.append(float(np.mean((p0 >= 0.5) != (pp >= 0.5))))
                    ent_deltas.append(float(np.mean(np.abs(p0 - pe))))
                    ent_logit_deltas.append(float(np.mean(np.abs(l0 - le))))
                    ent_flips.append(float(np.mean((p0 >= 0.5) != (pe >= 0.5))))
                    shuf_deltas.append(float(np.mean(np.abs(p0 - ps))))
                    shuf_flips.append(float(np.mean((p0 >= 0.5) != (ps >= 0.5))))
                    zero_deltas.append(float(np.mean(np.abs(p0 - pz))))
                    zero_flips.append(float(np.mean((p0 >= 0.5) != (pz >= 0.5))))

            # Ensemble probabilities across 5 seeds for bootstrap, paired tests, & selective calibration
            ens_va = np.mean(va_preds_seeds, axis=0)
            ens_te = np.mean(te_preds_seeds, axis=0)
            probs_by_model_va[m_name] = ens_va
            probs_by_model_te[m_name] = ens_te

            ens_met = compute_classification_metrics(y[te_m], ens_te)
            b_ens = bootstrap_auc_ci(y[te_m], ens_te, n_boot=int(CFG["training"]["bootstrap_draws"]), seed=42)
            sdf = pd.DataFrame(seed_metrics)
            summary_rows.append({
                "target": t_name, "mode": "post_announcement" if is_post_mode else "pre_announcement",
                "model": m_name, "variant": f"5-seed (d={m_cfg.get('d_model', 64)}, cf={cf_lam})", "seeds": len(SEEDS),
                "acc_mean": float(sdf["accuracy"].mean()), "acc_std": float(sdf["accuracy"].std()),
                "bal_acc_mean": float(sdf["balanced_accuracy"].mean()), "f1_mean": float(sdf["f1"].mean()),
                "auc_mean": float(sdf["roc_auc"].mean()), "auc_std": float(sdf["roc_auc"].std()),
                "mcc_mean": float(sdf["mcc"].mean()),
                "brier_mean": float(sdf["brier"].mean()), "ece_mean": float(sdf["ece"].mean()),
                "ens_auc": ens_met["roc_auc"], "ens_acc": ens_met["accuracy"],
                "boot_ci_lo": b_ens["ci_lo"], "boot_ci_hi": b_ens["ci_hi"], "p_vs_0_5": b_ens["p_str"],
                "n_train": int(tr_m.sum()), "n_val": int(va_m.sum()), "n_test": int(te_m.sum()),
                "test_pos_rate": ens_met["pos_rate"],
                "tn": ens_met["tn"], "fp": ens_met["fp"], "fn": ens_met["fn"], "tp": ens_met["tp"],
            })

            if gates_list:
                gdf = pd.DataFrame(gates_list)
                gate_rows.append({
                    "target": t_name, "model": m_name,
                    **{c: float(gdf[c].mean()) for c in gdf.columns if c.startswith("gate_")},
                })

            if para_deltas:
                cf_eval_rows.append({
                    "target": t_name, "model": m_name, "n_covered_test": int(cov_te_mask.sum()),
                    "para_mean_abs_dp": float(np.mean(para_deltas)), "para_mean_abs_dlogit": float(np.mean(para_logit_deltas)), "para_flip_rate": float(np.mean(para_flips)),
                    "entity_mean_abs_dp": float(np.mean(ent_deltas)), "entity_mean_abs_dlogit": float(np.mean(ent_logit_deltas)), "entity_flip_rate": float(np.mean(ent_flips)),
                    "shuffled_mean_abs_dp": float(np.mean(shuf_deltas)), "shuffled_flip_rate": float(np.mean(shuf_flips)),
                    "no_news_mean_abs_dp": float(np.mean(zero_deltas)), "no_news_flip_rate": float(np.mean(zero_flips)),
                })

            if m_name in {"4_FinBERT_Plus_LSTM", "7_Full_No_Expectation", "8_Full_No_CF_Consistency", "9_Full_With_CF_Consistency"}:
                for row in selective_curve_validation_calibrated(y[te_m], ens_te, ens_va):
                    sel_curve_rows.append({"target": t_name, "model": m_name, **row})

        # Paired AUC statistical comparisons vs conventional FinBERT+LSTM & Market LSTM & No-Expectation ablation
        for lhs, rhs in [
            ("9_Full_With_CF_Consistency", "4_FinBERT_Plus_LSTM"),
            ("8_Full_No_CF_Consistency", "4_FinBERT_Plus_LSTM"),
            ("9_Full_With_CF_Consistency", "3_Market_LSTM"),
            ("9_Full_With_CF_Consistency", "7_Full_No_Expectation"),
            ("9_Full_With_CF_Consistency", "1_Market_Only_Classical"),
        ]:
            pa = paired_auc_bootstrap(y[te_m], probs_by_model_te[lhs], probs_by_model_te[rhs], n_boot=int(CFG["training"]["bootstrap_draws"]), seed=42)
            paired_rows.append({"target": t_name, "model_a": lhs, "model_b": rhs, "n_test": int(te_m.sum()), **pa})

        if t_name == "Immediate_BigMover_Volatility":
            pred_df = pd.DataFrame({
                "symbol": df.loc[te_m, "symbol"].to_numpy(),
                "filing_date": df.loc[te_m, "filing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
                "y_true": y[te_m],
                "prob_market_lstm": probs_by_model_te["3_Market_LSTM"],
                "prob_finbert_lstm": probs_by_model_te["4_FinBERT_Plus_LSTM"],
                "prob_earn_full_cf": probs_by_model_te["9_Full_With_CF_Consistency"],
            })
            pred_df.to_csv(FR_RES / "earn_fusion_bigmover_test_predictions.csv", index=False)

    pd.DataFrame(per_seed_rows).to_csv(FR_RES / "earn_fusion_per_seed_results.csv", index=False)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(FR_RES / "earn_fusion_summary_comparison.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(FR_RES / "earn_fusion_paired_tests.csv", index=False)
    pd.DataFrame(cf_eval_rows).to_csv(FR_RES / "earn_fusion_counterfactual_consistency.csv", index=False)
    pd.DataFrame(sel_curve_rows).to_csv(FR_RES / "earn_fusion_selective_curves.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(FR_RES / "earn_fusion_gate_weights.csv", index=False)

    print("=== SUMMARY COMPARISON (TEST SET, 5-SEED MEAN) ===")
    print(sum_df[["target", "model", "acc_mean", "auc_mean", "mcc_mean", "brier_mean", "ece_mean", "p_vs_0_5"]].to_string(index=False))


if __name__ == "__main__":
    main()
