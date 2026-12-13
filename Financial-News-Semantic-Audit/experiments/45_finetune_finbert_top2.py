import os
import random
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

BASE = Path(__file__).resolve().parent.parent
MASTER_FILE = BASE / "data/processed/all_stocks_with_split_clean_indexed.csv"
OUT_FILE = BASE / "results/finbert_top2_finetune_check.csv"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class HeadlineDS(Dataset):
    def __init__(self, enc, labels):
        self.enc = enc
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "y": self.labels[idx],
        }


class FinBertTop2Classifier(nn.Module):
    def __init__(self, model_name="ProsusAI/finbert"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        for name, param in self.encoder.named_parameters():
            if not ("encoder.layer.10" in name or "encoder.layer.11" in name or "pooler" in name):
                param.requires_grad = False
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(768, 1),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = torch.sum(out.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.head(pooled).squeeze(1)


def main():
    df = pd.read_csv(MASTER_FILE)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "validation"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert", local_files_only=True)
    enc_tr = tok(tr["representative_headline"].fillna("").astype(str).tolist(), padding=True, truncation=True, max_length=48, return_tensors="pt")
    enc_va = tok(va["representative_headline"].fillna("").astype(str).tolist(), padding=True, truncation=True, max_length=48, return_tensors="pt")
    enc_te = tok(te["representative_headline"].fillna("").astype(str).tolist(), padding=True, truncation=True, max_length=48, return_tensors="pt")

    y_tr = tr["nextday_target"].to_numpy(dtype=np.int64)
    y_va = va["nextday_target"].to_numpy(dtype=np.int64)
    y_te = te["nextday_target"].to_numpy(dtype=np.int64)

    dl_tr = DataLoader(HeadlineDS(enc_tr, y_tr), batch_size=64, shuffle=True)
    dl_va = DataLoader(HeadlineDS(enc_va, y_va), batch_size=128, shuffle=False)
    dl_te = DataLoader(HeadlineDS(enc_te, y_te), batch_size=128, shuffle=False)

    model = FinBertTop2Classifier()
    pos_w = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)

    best_auc, best_state = -1.0, None
    for ep in range(1, 4):
        model.train()
        for batch in dl_tr:
            opt.zero_grad()
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = crit(logits, batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vp = []
        with torch.no_grad():
            for batch in dl_va:
                vp.append(torch.sigmoid(model(batch["input_ids"], batch["attention_mask"])).numpy())
        p_va = np.concatenate(vp)
        auc_va = roc_auc_score(y_va, p_va)
        print(f"Epoch {ep}: val_auc={auc_va:.4f}")
        if auc_va > best_auc:
            best_auc = auc_va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    tp = []
    with torch.no_grad():
        for batch in dl_te:
            tp.append(torch.sigmoid(model(batch["input_ids"], batch["attention_mask"])).numpy())
    p_te = np.concatenate(tp)
    preds = (p_te >= 0.5).astype(int)

    row = {
        "model": "FinBERT_Top2Layers_FineTuned",
        "best_val_auc": float(best_auc),
        "test_accuracy": float(accuracy_score(y_te, preds)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_te, preds)),
        "test_f1": float(f1_score(y_te, preds, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_te, p_te)),
        "test_mcc": float(matthews_corrcoef(y_te, preds)) if len(np.unique(preds)) > 1 else 0.0,
    }
    pd.DataFrame([row]).to_csv(OUT_FILE, index=False)
    print("\n=== FINBERT TOP-2 LAYERS FINE-TUNED RESULT ===")
    print(pd.DataFrame([row]).to_string(index=False))


if __name__ == "__main__":
    main()
