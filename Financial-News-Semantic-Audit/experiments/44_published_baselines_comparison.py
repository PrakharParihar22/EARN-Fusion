import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, matthews_corrcoef
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
TEXT_FILE = BASE / "data/processed/all_stocks_finbert_embeddings_clean.npz"
MARKET_FILE = BASE / "data/processed/all_stocks_market_sequences_clean.npz"
RAW_SPLIT_FILE = BASE / "data/processed/all_stocks_with_split.csv"
OUT_FILE = BASE / "results/published_architectures_comparison.csv"

SEEDS = [42, 43, 44, 45, 46]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class ChenStyleFinBertLSTM(nn.Module):
    """Concatenated LSTM + FinBERT MLP head (Chen et al., 2024 style)."""
    def __init__(self, m_dim=16, t_dim=768, hidden=64, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(m_dim, hidden, batch_first=True)
        self.m_proj = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.LayerNorm(64), nn.Dropout(drop))
        self.t_proj = nn.Sequential(nn.Linear(t_dim, 128), nn.ReLU(), nn.LayerNorm(128), nn.Dropout(drop),
                                    nn.Linear(128, 64), nn.ReLU(), nn.LayerNorm(64))
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, xm, xt):
        _, (h, _) = self.lstm(xm)
        return self.head(torch.cat([self.m_proj(h[-1]), self.t_proj(xt)], dim=1)).squeeze(1)


class HANStyleAttentionFusion(nn.Module):
    """Temporal Attention over market states queried by text representation (Hu et al., 2018 HAN style)."""
    def __init__(self, m_dim=16, t_dim=768, hidden=64, drop=0.3):
        super().__init__()
        self.gru = nn.GRU(m_dim, hidden, batch_first=True)
        self.t_proj = nn.Sequential(nn.Linear(t_dim, hidden), nn.Tanh(), nn.Dropout(drop))
        self.attn_w = nn.Linear(hidden * 2, hidden)
        self.attn_v = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Dropout(drop), nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, xm, xt):
        seq_out, _ = self.gru(xm)  # (B, T, H)
        t_vec = self.t_proj(xt)    # (B, H)
        t_exp = t_vec.unsqueeze(1).expand_as(seq_out)
        scores = self.attn_v(torch.tanh(self.attn_w(torch.cat([seq_out, t_exp], dim=-1))))
        alphas = torch.softmax(scores, dim=1)
        ctx = torch.sum(alphas * seq_out, dim=1)
        return self.head(torch.cat([ctx, t_vec], dim=1)).squeeze(1)


class MANSFStyleBilinearFusion(nn.Module):
    """Bilinear Market-Text interaction fusion (Sawhney et al., EMNLP 2020 MAN-SF style)."""
    def __init__(self, m_dim=16, t_dim=768, hidden=64, drop=0.3):
        super().__init__()
        self.gru = nn.GRU(m_dim, hidden, batch_first=True)
        self.m_proj = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.LayerNorm(32))
        self.t_proj = nn.Sequential(nn.Linear(t_dim, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 32), nn.ReLU(), nn.LayerNorm(32))
        self.bilinear = nn.Bilinear(32, 32, 32)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1))

    def forward(self, xm, xt):
        out, _ = self.gru(xm)
        m = self.m_proj(out[:, -1, :])
        t = self.t_proj(xt)
        return self.head(self.bilinear(m, t)).squeeze(1)


class StockNetStyleGatedGRU(nn.Module):
    """Gated GRU + Text latent fusion (Xu & Cohen, ACL 2018 StockNet style)."""
    def __init__(self, m_dim=16, t_dim=768, hidden=64, drop=0.3):
        super().__init__()
        self.gru = nn.GRU(m_dim, hidden, batch_first=True)
        self.m_proj = nn.Sequential(nn.Linear(hidden, 32), nn.Tanh())
        self.t_proj = nn.Sequential(nn.Linear(t_dim, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 32), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(64, 32), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(32, 1))

    def forward(self, xm, xt):
        _, h = self.gru(xm)
        m = self.m_proj(h[-1])
        t = self.t_proj(xt)
        g = self.gate(torch.cat([m, t], dim=1))
        z = g * m + (1.0 - g) * t
        return self.head(z).squeeze(1)


def train_and_eval(cls, Xm_tr, Xt_tr, y_tr, Xm_va, Xt_va, y_va, Xm_te, Xt_te, y_te, seed):
    set_seed(seed)
    model = cls(m_dim=Xm_tr.shape[2], t_dim=Xt_tr.shape[1])
    pos_w = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(torch.tensor(Xm_tr), torch.tensor(Xt_tr), torch.tensor(y_tr, dtype=torch.float32)), batch_size=64, shuffle=True)

    best_auc, best_state, pat = -1.0, None, 7
    for _ in range(35):
        model.train()
        for xb_m, xb_t, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb_m, xb_t), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(torch.tensor(Xm_va), torch.tensor(Xt_va))).numpy()
        auc = roc_auc_score(y_va, p_va)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            pat = 7
        else:
            pat -= 1
            if pat <= 0:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(model(torch.tensor(Xm_te), torch.tensor(Xt_te))).numpy()
    preds = (p_te >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_te, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_te, p_te)),
        "mcc": float(matthews_corrcoef(y_te, preds)) if len(np.unique(preds)) > 1 else 0.0,
    }


def main():
    t_npz = np.load(TEXT_FILE)
    m_npz = np.load(MARKET_FILE)
    X_txt = t_npz["X_text"].astype(np.float32)
    X_mkt = m_npz["X_market"].astype(np.float32)
    y = t_npz["y"].astype(np.int64)
    splits = t_npz["splits"]

    tr, va, te = splits == "train", splits == "validation", splits == "test"
    tm, ts = X_txt[tr].mean(0, keepdims=True), X_txt[tr].std(0, keepdims=True) + 1e-6
    mm, ms = X_mkt[tr].mean((0, 1), keepdims=True), X_mkt[tr].std((0, 1), keepdims=True) + 1e-6
    Xt_tr, Xt_va, Xt_te = (X_txt[tr] - tm) / ts, (X_txt[va] - tm) / ts, (X_txt[te] - tm) / ts
    Xm_tr, Xm_va, Xm_te = (X_mkt[tr] - mm) / ms, (X_mkt[va] - mm) / ms, (X_mkt[te] - mm) / ms

    archs = [
        ("Chen2024_Style_FinBERT_LSTM", ChenStyleFinBertLSTM),
        ("Hu2018_Style_HAN_Attention", HANStyleAttentionFusion),
        ("Sawhney2020_Style_MANSF_Bilinear", MANSFStyleBilinearFusion),
        ("XuCohen2018_Style_StockNet_GatedGRU", StockNetStyleGatedGRU),
    ]

    rows = []
    for name, cls in archs:
        for seed in SEEDS:
            m = train_and_eval(cls, Xm_tr, Xt_tr, y[tr], Xm_va, Xt_va, y[va], Xm_te, Xt_te, y[te], seed)
            rows.append({"architecture": name, "seed": seed, **m})

    # Also demonstrate Chen-style same-day target + global scaling inflation check on all_stocks_with_split.csv
    raw = pd.read_csv(RAW_SPLIT_FILE)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    raw["prev_close"] = raw.groupby("symbol")["close"].shift(1)
    raw["sameday_target"] = (raw["close"] > raw["prev_close"]).astype(int)
    feat_cols = ["open", "high", "low", "close", "adjclose", "volume", "rsi", "12-Day EMA", "26-Day EMA", "MACD", "SAR"]
    feat_cols = [c for c in feat_cols if c in raw.columns]
    raw_clean = raw.dropna(subset=feat_cols + ["prev_close"]).copy()
    r_tr = raw_clean["split"] == "train"
    r_te = raw_clean["split"] == "test"
    # Same-day target (close > prev_close) with global scaling as in chen_original/finbert-lstm.py
    X_raw_glob = StandardScaler().fit_transform(raw_clean[feat_cols].to_numpy())
    clf_leak = LogisticRegression(max_iter=1000).fit(X_raw_glob[r_tr], raw_clean.loc[r_tr, "sameday_target"])
    p_leak = clf_leak.predict_proba(X_raw_glob[r_te])[:, 1]
    pr_leak = (p_leak >= 0.5).astype(int)
    y_leak_te = raw_clean.loc[r_te, "sameday_target"].to_numpy()

    # Clean next-day target with train-only scaling on same columns
    sc = StandardScaler().fit(raw_clean.loc[r_tr, feat_cols].to_numpy())
    X_raw_clean = sc.transform(raw_clean[feat_cols].to_numpy())
    clf_noleak = LogisticRegression(max_iter=1000).fit(X_raw_clean[r_tr], raw_clean.loc[r_tr, "nextday_target"])
    p_noleak = clf_noleak.predict_proba(X_raw_clean[r_te])[:, 1]
    pr_noleak = (p_noleak >= 0.5).astype(int)
    y_noleak_te = raw_clean.loc[r_te, "nextday_target"].to_numpy()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_FILE, index=False)

    print("=== PUBLISHED ARCHITECTURES HEAD-TO-HEAD ON CLEAN TRACK 1 TEST (n=688, 5 SEEDS) ===")
    summary = df.groupby("architecture")[["accuracy", "balanced_accuracy", "f1", "roc_auc", "mcc"]].agg(["mean", "std"])
    print(summary.to_string())

    print("\n=== TARGET-LEAKAGE DIAGNOSTIC (CHEN ET AL. SAME-DAY TARGET vs CLEAN NEXT-DAY TARGET) ===")
    print(f"Uncontrolled Same-Day Target (close > prev_close, global scaler): Acc={accuracy_score(y_leak_te, pr_leak):.4f}, AUC={roc_auc_score(y_leak_te, p_leak):.4f}, MCC={matthews_corrcoef(y_leak_te, pr_leak):.4f}")
    print(f"Audited Next-Day Target (nextday_target, train-only scaler):      Acc={accuracy_score(y_noleak_te, pr_noleak):.4f}, AUC={roc_auc_score(y_noleak_te, p_noleak):.4f}, MCC={matthews_corrcoef(y_noleak_te, pr_noleak):.4f}")


if __name__ == "__main__":
    main()
