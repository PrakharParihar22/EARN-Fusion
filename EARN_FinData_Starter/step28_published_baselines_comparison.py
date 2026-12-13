import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parent
S40 = ROOT / "outputs" / "step24"
OUT = ROOT / "outputs" / "step28"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class ChenStyleFinBertLSTM(nn.Module):
    def __init__(self, m_dim=4, t_dim=769, hidden=32, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(m_dim, hidden, batch_first=True)
        self.m_proj = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.LayerNorm(32), nn.Dropout(drop))
        self.t_proj = nn.Sequential(nn.Linear(t_dim, 64), nn.ReLU(), nn.LayerNorm(64), nn.Dropout(drop),
                                    nn.Linear(64, 32), nn.ReLU(), nn.LayerNorm(32))
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1))

    def forward(self, xm, xt):
        _, (h, _) = self.lstm(xm)
        return self.head(torch.cat([self.m_proj(h[-1]), self.t_proj(xt)], dim=1)).squeeze(1)


class HANStyleAttentionFusion(nn.Module):
    def __init__(self, m_dim=4, t_dim=769, hidden=32, drop=0.3):
        super().__init__()
        self.gru = nn.GRU(m_dim, hidden, batch_first=True)
        self.t_proj = nn.Sequential(nn.Linear(t_dim, hidden), nn.Tanh(), nn.Dropout(drop))
        self.attn_w = nn.Linear(hidden * 2, hidden)
        self.attn_v = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Dropout(drop), nn.Linear(hidden * 2, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, xm, xt):
        seq_out, _ = self.gru(xm)
        t_vec = self.t_proj(xt)
        t_exp = t_vec.unsqueeze(1).expand_as(seq_out)
        scores = self.attn_v(torch.tanh(self.attn_w(torch.cat([seq_out, t_exp], dim=-1))))
        alphas = torch.softmax(scores, dim=1)
        ctx = torch.sum(alphas * seq_out, dim=1)
        return self.head(torch.cat([ctx, t_vec], dim=1)).squeeze(1)


class MANSFStyleBilinearFusion(nn.Module):
    def __init__(self, m_dim=4, t_dim=769, hidden=32, drop=0.3):
        super().__init__()
        self.gru = nn.GRU(m_dim, hidden, batch_first=True)
        self.m_proj = nn.Sequential(nn.Linear(hidden, 24), nn.ReLU(), nn.LayerNorm(24))
        self.t_proj = nn.Sequential(nn.Linear(t_dim, 48), nn.ReLU(), nn.Dropout(drop), nn.Linear(48, 24), nn.ReLU(), nn.LayerNorm(24))
        self.bilinear = nn.Bilinear(24, 24, 24)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(drop), nn.Linear(24, 1))

    def forward(self, xm, xt):
        out, _ = self.gru(xm)
        m = self.m_proj(out[:, -1, :])
        t = self.t_proj(xt)
        return self.head(self.bilinear(m, t)).squeeze(1)


class StockNetStyleGatedGRU(nn.Module):
    def __init__(self, m_dim=4, t_dim=769, hidden=32, drop=0.3):
        super().__init__()
        self.gru = nn.GRU(m_dim, hidden, batch_first=True)
        self.m_proj = nn.Sequential(nn.Linear(hidden, 24), nn.Tanh())
        self.t_proj = nn.Sequential(nn.Linear(t_dim, 48), nn.ReLU(), nn.Dropout(drop), nn.Linear(48, 24), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(48, 24), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(24, 1))

    def forward(self, xm, xt):
        _, h = self.gru(xm)
        m = self.m_proj(h[-1])
        t = self.t_proj(xt)
        g = self.gate(torch.cat([m, t], dim=1))
        return self.head(g * m + (1.0 - g) * t).squeeze(1)


def train_and_eval(cls, Xm_tr, Xt_tr, y_tr, Xm_va, Xt_va, y_va, Xm_te, Xt_te, y_te, seed):
    set_seed(seed)
    model = cls(m_dim=Xm_tr.shape[2], t_dim=Xt_tr.shape[1])
    pos_w = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    dl = DataLoader(TensorDataset(torch.tensor(Xm_tr), torch.tensor(Xt_tr), torch.tensor(y_tr, dtype=torch.float32)), batch_size=64, shuffle=True)

    best_auc, best_state, pat = -1.0, None, 8
    for _ in range(40):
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
            pat = 8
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
    npz = np.load(S40 / "multibackbone_event_features.npz", allow_pickle=True)
    vm = npz["valid_seq"].astype(bool)
    Xm = npz["X_market_seq"][vm].astype(np.float32)
    y = npz["y"][vm].astype(np.int64)
    splits = npz["splits"][vm]
    tr, va, te = splits == "train", splits == "validation", splits == "test"

    mm, ms = Xm[tr].mean((0, 1), keepdims=True), Xm[tr].std((0, 1), keepdims=True) + 1e-6
    Xm_tr, Xm_va, Xm_te = (Xm[tr] - mm) / ms, (Xm[va] - mm) / ms, (Xm[te] - mm) / ms

    has_n = npz["direct_30d_has_news"][vm]
    Xt = np.hstack([npz["direct_30d_finbert_title"][vm], has_n[:, None].astype(np.float32)]).astype(np.float32)
    tm, ts = Xt[tr].mean(0, keepdims=True), Xt[tr].std(0, keepdims=True) + 1e-6
    Xt_tr, Xt_va, Xt_te = (Xt[tr] - tm) / ts, (Xt[va] - tm) / ts, (Xt[te] - tm) / ts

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

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "earn_published_architectures_comparison.csv", index=False)
    print("=== PUBLISHED ARCHITECTURES HEAD-TO-HEAD ON CLEAN EARN TEST (n=267, 5 SEEDS, Direct-30d) ===")
    print(df.groupby("architecture")[["accuracy", "balanced_accuracy", "f1", "roc_auc", "mcc"]].agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
