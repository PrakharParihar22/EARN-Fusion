"""Bottleneck 2 Experiment: Evaluate Official SEC Exhibit 99.1 Press Releases on PEAD_5d_Direction.

Strictly point-in-time valid for Post-Announcement PEAD (executed at t_post AFTER Form 8-K
Item 2.02 + Exhibit 99.1 acceptanceDateTime). Encodes the 1,753 extracted SEC Exhibit 99.1
press releases (98.87% coverage vs 12.80% pre-filing news baseline) via local ProsusAI/finbert
and runs the exact 5-seed (42..46) comparison on PEAD_5d_Direction (purged splits).

Outputs:
  - final_research/results/sec_ex991_finbert_cache.npz
  - final_research/results/sec_ex991_pead_per_seed.csv
  - final_research/results/sec_ex991_pead_ablation.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "final_research" / "src"))

from data_utils import train_only_impute_and_scale  # noqa: E402
from earn_fusion import EARNFusionClassifier  # noqa: E402
from metrics import (  # noqa: E402
    bootstrap_auc_ci,
    compute_classification_metrics,
    paired_auc_bootstrap,
)

CFG = json.loads((ROOT / "final_research" / "configs" / "experiment_config.json").read_text())
FR_RES = ROOT / "final_research" / "results"
EX_CSV = FR_RES / "sec_ex991_texts.csv"
CACHE_NPZ = FR_RES / "sec_ex991_finbert_cache.npz"
SEEDS = CFG["seeds"]

MKT_TAB_COLS = [
    "return_1d", "excess_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
    "excess_mom_5d", "excess_mom_20d", "volatility_5d", "volatility_20d", "volume_ratio_20d", "hl_range",
]
EXP_COLS = [
    "pit_eps_last", "pit_eps_expected_srw", "pit_eps_yoy_diff",
    "pit_eps_sue_4q", "pit_rev_yoy_growth", "pit_net_margin",
]
CTX_COLS_BASE = [
    "hist_4q_abs_move", "hist_4q_abs_std", "pit_days_since_filing",
    "direct_news_7d_log1p", "all_news_30d_log1p",
]


def _clean_lead_filename(txt: str) -> str:
    s = "" if pd.isna(txt) else str(txt).strip()
    return re.sub(r"^[\w.\-/]+\.html?\s+", "", s, flags=re.I).strip()


def encode_ex991_finbert(texts: list[str], has_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if CACHE_NPZ.exists():
        z = np.load(CACHE_NPZ)
        return z["X_ex991_emb"].astype(np.float32), z["X_ex991_sent"].astype(np.float32)

    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert", local_files_only=True)
    enc = AutoModel.from_pretrained("ProsusAI/finbert", local_files_only=True)
    sent_mod = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", local_files_only=True)
    enc.eval()
    sent_mod.eval()

    n = len(texts)
    embs = np.zeros((n, 768), dtype=np.float32)
    sents = np.zeros((n, 3), dtype=np.float32)

    valid_idx = [i for i in range(n) if has_mask[i] > 0.5]
    print(f"Encoding {len(valid_idx)} SEC Exhibit 99.1 texts with cached ProsusAI/finbert...", flush=True)
    bs = 32
    with torch.no_grad():
        for start in range(0, len(valid_idx), bs):
            batch_idx = valid_idx[start : start + bs]
            batch_txt = [texts[i][:1500] for i in batch_idx]
            inp = tok(batch_txt, padding=True, truncation=True, max_length=256, return_tensors="pt")
            cls_v = enc(**inp).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
            pr_v = torch.softmax(sent_mod(**inp).logits, dim=-1).cpu().numpy().astype(np.float32)
            for k, orig_i in enumerate(batch_idx):
                embs[orig_i] = cls_v[k]
                sents[orig_i] = pr_v[k]
            if (start // bs + 1) % 10 == 0 or start + bs >= len(valid_idx):
                print(f"  Encoded {min(start + bs, len(valid_idx))}/{len(valid_idx)}", flush=True)

    np.savez_compressed(CACHE_NPZ, X_ex991_emb=embs, X_ex991_sent=sents, has_ex991=has_mask.astype(np.float32))
    return embs, sents


def _standardize_3d(X: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    m = X[tr_mask].mean(axis=(0, 1), keepdims=True)
    s = X[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6
    return ((X - m) / s).astype(np.float32)


def _train_seed(cfg: dict, arrays: dict, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mod = EARNFusionClassifier(**cfg)

    def _pack(mask):
        return (
            torch.tensor(arrays["X_txt_emb"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_txt_meta"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_mkt_seq"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_mkt_tab"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_exp"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_rep"][mask], dtype=torch.float32),
            torch.tensor(arrays["rep_avail"][mask], dtype=torch.float32),
            torch.tensor(arrays["X_ctx"][mask], dtype=torch.float32),
        )

    tr_t, va_t, te_t = _pack(tr), _pack(va), _pack(te)
    y_tr_t = torch.tensor(y[tr], dtype=torch.float32)
    pos_cnt = max(1, int((y[tr] == 1).sum()))
    neg_cnt = max(1, int((y[tr] == 0).sum()))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32))
    opt = torch.optim.AdamW(
        mod.parameters(),
        lr=float(CFG["training"]["learning_rate"]),
        weight_decay=float(CFG["training"]["weight_decay"]),
    )
    dl = DataLoader(TensorDataset(*tr_t, y_tr_t), batch_size=int(CFG["training"]["batch_size"]), shuffle=True)

    best_auc, best_state = -1.0, None
    patience = int(CFG["training"]["patience"])
    pat = patience
    for _ in range(int(CFG["training"]["epochs"])):
        mod.train()
        for *feats, yb in dl:
            opt.zero_grad()
            loss = crit(mod(*feats), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
        mod.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(mod(*va_t)).numpy()
        auc = roc_auc_score(y[va], p_va) if len(np.unique(y[va])) > 1 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in mod.state_dict().items()}
            pat = patience
        else:
            pat -= 1
            if pat <= 0:
                break

    if best_state is not None:
        mod.load_state_dict(best_state)
    mod.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(mod(*te_t)).numpy()
        p_va = torch.sigmoid(mod(*va_t)).numpy()
    return p_va, p_te


def main() -> None:
    df = pd.read_csv(FR_RES / "earn_fusion_events_table.csv")
    ex = pd.read_csv(EX_CSV)
    npz = np.load(FR_RES / "earn_fusion_dataset.npz")

    has_ex = (ex["text_len"].fillna(0).to_numpy() >= 40).astype(np.float32)
    texts = [_clean_lead_filename(t) if h > 0.5 else "" for t, h in zip(ex["ex991_text"], has_ex)]
    emb_raw, sent_raw = encode_ex991_finbert(texts, has_ex)

    tr_all = (df["split"] == "train").to_numpy()
    va_all = (df["split"] == "validation").to_numpy()
    te_all = (df["split"] == "test").to_numpy()
    valid = df["pead_split_safe"].to_numpy(dtype=bool)
    tr_m, va_m, te_m = tr_all & valid, va_all & valid, te_all & valid

    t_mean = emb_raw[tr_all].mean(axis=0, keepdims=True)
    t_std = emb_raw[tr_all].std(axis=0, keepdims=True) + 1e-6
    X_txt_emb = ((emb_raw - t_mean) / t_std).astype(np.float32)
    X_txt_meta = np.hstack([sent_raw, has_ex[:, None]]).astype(np.float32)

    X_mkt_tab, _, _, _ = train_only_impute_and_scale(df[MKT_TAB_COLS].to_numpy(dtype=np.float32), tr_all)
    X_mkt_seq_post = _standardize_3d(npz["X_mkt_seq_post"], tr_all)
    X_exp_scaled, _, _, _ = train_only_impute_and_scale(df[EXP_COLS].to_numpy(dtype=np.float32), tr_all)
    X_exp = np.hstack([X_exp_scaled, np.zeros((len(df), 1), dtype=np.float32)]).astype(np.float32)

    rep_raw = np.column_stack([
        df["imm_return"].to_numpy(dtype=np.float32),
        df["imm_abs_return"].to_numpy(dtype=np.float32),
        df["post_xbrl_eps"].fillna(0.0).to_numpy(dtype=np.float32) - df["pit_eps_expected_srw"].fillna(0.0).to_numpy(dtype=np.float32),
    ])
    X_rep, _, _, _ = train_only_impute_and_scale(rep_raw, tr_all)
    ctx_base, _, _, _ = train_only_impute_and_scale(df[CTX_COLS_BASE].to_numpy(dtype=np.float32), tr_all)
    X_ctx = np.hstack([ctx_base, df["is_post_session"].to_numpy(dtype=np.float32)[:, None]]).astype(np.float32)
    rep_avail = np.ones((len(df), 1), dtype=np.float32)

    arrays = {
        "X_txt_emb": X_txt_emb, "X_txt_meta": X_txt_meta,
        "X_mkt_seq": X_mkt_seq_post, "X_mkt_tab": X_mkt_tab,
        "X_exp": X_exp, "X_rep": X_rep, "rep_avail": rep_avail, "X_ctx": X_ctx,
    }
    y = df["pead_5d_direction"].to_numpy(dtype=np.int64)

    # Load baseline PEAD numbers from earn_fusion_summary_comparison.csv
    base_sum = pd.read_csv(FR_RES / "earn_fusion_summary_comparison.csv")
    base_pead = base_sum[base_sum["target"] == "PEAD_5d_Direction"].set_index("model")

    specs = [
        ("2_FinBERT_Only", dict(use_text=True, use_market=False, use_earn=False, fusion_mode="concat")),
        ("4_FinBERT_Plus_LSTM", dict(use_text=True, use_market=True, use_earn=False, fusion_mode="concat")),
        ("6_FinBERT_LSTM_EARN_Concat", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="concat")),
        ("8_Full_No_CF_Consistency", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="gated")),
    ]

    seed_rows = []
    sum_rows = []
    y_te = y[te_m]

    for m_name, m_cfg in specs:
        te_preds = []
        accs, f1s, aucs, mccs, briers, eces = [], [], [], [], [], []
        for seed in SEEDS:
            _, p_te = _train_seed(m_cfg, arrays, y, tr_m, va_m, te_m, seed)
            te_preds.append(p_te)
            met = compute_classification_metrics(y_te, p_te)
            seed_rows.append({"model": m_name, "seed": seed, **met})
            accs.append(met["accuracy"])
            f1s.append(met["f1"])
            aucs.append(met["roc_auc"])
            mccs.append(met["mcc"])
            briers.append(met["brier"])
            eces.append(met["ece"])

        ens = np.mean(te_preds, axis=0)
        m_ens = compute_classification_metrics(y_te, ens)
        b_res = bootstrap_auc_ci(
            y_te,
            ens,
            n_boot=int(CFG["training"]["bootstrap_draws"]),
            seed=int(CFG["training"]["bootstrap_seed"]),
        )
        ci_l, ci_h, p_val = b_res["ci_lo"], b_res["ci_hi"], b_res["p_str"]

        b_acc = float(base_pead.loc[m_name, "acc_mean"]) if m_name in base_pead.index else np.nan
        b_auc = float(base_pead.loc[m_name, "auc_mean"]) if m_name in base_pead.index else np.nan
        b_ece = float(base_pead.loc[m_name, "ece_mean"]) if m_name in base_pead.index else np.nan
        sum_rows.append({
            "target": "PEAD_5d_Direction",
            "model": m_name,
            "ex991_cov": float(has_ex[te_m].mean()),
            "base_acc_mean": b_acc,
            "ex991_acc_mean": float(np.mean(accs)),
            "base_auc_mean": b_auc,
            "ex991_auc_mean": float(np.mean(aucs)),
            "ex991_auc_std": float(np.std(aucs)),
            "ex991_ens_auc": float(m_ens["roc_auc"]),
            "auc_ci_low": float(ci_l),
            "auc_ci_high": float(ci_h),
            "p_vs_0_5": p_val,
            "base_ece_mean": b_ece,
            "ex991_ece_mean": float(np.mean(eces)),
            "delta_auc": float(np.mean(aucs) - b_auc) if np.isfinite(b_auc) else np.nan,
            "delta_acc": float(np.mean(accs) - b_acc) if np.isfinite(b_acc) else np.nan,
        })

    seed_df = pd.DataFrame(seed_rows)
    sum_df = pd.DataFrame(sum_rows)
    seed_df.to_csv(FR_RES / "sec_ex991_pead_per_seed.csv", index=False)
    sum_df.to_csv(FR_RES / "sec_ex991_pead_ablation.csv", index=False)
    print("\n=== BOTTLENECK 2 RESULT: PEAD_5d_Direction (12.8% News -> 98.87% SEC Exhibit 99.1) ===", flush=True)
    print(sum_df[["model", "base_acc_mean", "ex991_acc_mean", "base_auc_mean", "ex991_auc_mean", "ex991_ens_auc", "p_vs_0_5", "base_ece_mean", "ex991_ece_mean"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
