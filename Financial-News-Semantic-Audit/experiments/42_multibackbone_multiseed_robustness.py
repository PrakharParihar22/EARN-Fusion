import os
import sys
import random
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModel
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

BASE = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE))
from src.models.deep_fusion import DeepFusionModel

MASTER_FILE = BASE / "data/processed/all_stocks_with_split_clean_indexed.csv"
TEXT_FILE = BASE / "data/processed/all_stocks_finbert_embeddings_clean.npz"
MARKET_FILE = BASE / "data/processed/all_stocks_market_sequences_clean.npz"
SEMANTIC_FILE = BASE / "semantic_audit/controlled_semantic_perturbations_verified.csv"
PARAPHRASE_FILE = BASE / "semantic_audit/final_paraphrase_controls.csv"
OUT_RESULTS = BASE / "results"
OUT_AUDIT = BASE / "semantic_audit"

SEEDS = [42, 43, 44, 45, 46]
C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
BACKBONES = {
    "finbert": "ProsusAI/finbert",
    "distilbert": "distilbert-base-uncased",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mean_pool(last_hidden, mask):
    m = mask.unsqueeze(-1).expand(last_hidden.size()).float()
    return (torch.sum(last_hidden * m, dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)).cpu().numpy()


def encode_unique(texts: list[str], model_name: str, batch_size: int = 128) -> np.ndarray:
    uniq = list(dict.fromkeys(texts))
    print(f"Encoding {len(uniq)} unique headlines (from {len(texts)}) with {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mod = AutoModel.from_pretrained(model_name, local_files_only=True)
    mod.eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(uniq), batch_size):
            enc = tok(uniq[i:i + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt")
            out = mod(**enc)
            vecs.append(mean_pool(out.last_hidden_state, enc["attention_mask"]).astype(np.float32))
    mat = np.vstack(vecs)
    mapping = {t: mat[idx] for idx, t in enumerate(uniq)}
    return np.vstack([mapping[t] for t in texts])


def run_multiseed_deep_fusion():
    t_npz = np.load(TEXT_FILE)
    m_npz = np.load(MARKET_FILE)
    X_txt = t_npz["X_text"].astype(np.float32)
    X_mkt = m_npz["X_market"].astype(np.float32)
    y = t_npz["y"].astype(np.int64)
    splits = t_npz["splits"]

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    # Standardize using train statistics only
    t_mean, t_std = X_txt[tr].mean(0, keepdims=True), X_txt[tr].std(0, keepdims=True) + 1e-6
    m_mean, m_std = X_mkt[tr].mean((0, 1), keepdims=True), X_mkt[tr].std((0, 1), keepdims=True) + 1e-6
    Xt_tr, Xt_va, Xt_te = (X_txt[tr] - t_mean) / t_std, (X_txt[va] - t_mean) / t_std, (X_txt[te] - t_mean) / t_std
    Xm_tr, Xm_va, Xm_te = (X_mkt[tr] - m_mean) / m_std, (X_mkt[va] - m_mean) / m_std, (X_mkt[te] - m_mean) / m_std

    pos_w = torch.tensor([(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())], dtype=torch.float32)
    rows = []
    for seed in SEEDS:
        set_seed(seed)
        model = DeepFusionModel(market_input_size=X_mkt.shape[2], text_input_size=X_txt.shape[1])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        dl = DataLoader(
            TensorDataset(torch.tensor(Xm_tr), torch.tensor(Xt_tr), torch.tensor(y[tr], dtype=torch.float32)),
            batch_size=64,
            shuffle=True,
        )
        best_auc, best_state, pat = -1.0, None, 8
        for _ in range(40):
            model.train()
            for xm_b, xt_b, yb in dl:
                opt.zero_grad()
                loss = criterion(model(xm_b, xt_b), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(torch.tensor(Xm_va), torch.tensor(Xt_va))).numpy()
            auc_va = roc_auc_score(y[va], p_va)
            if auc_va > best_auc:
                best_auc = auc_va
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
        rows.append({
            "model": "DeepFusion_BalancedBCE",
            "seed": seed,
            "best_val_auc": float(best_auc),
            "test_accuracy": float(accuracy_score(y[te], preds)),
            "test_balanced_accuracy": float(balanced_accuracy_score(y[te], preds)),
            "test_f1": float(f1_score(y[te], preds, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y[te], p_te)),
            "test_mcc": float(matthews_corrcoef(y[te], preds)) if len(np.unique(preds)) > 1 else 0.0,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_RESULTS / "deep_fusion_multiseed_balanced.csv", index=False)
    print("\n=== MULTI-SEED BALANCED DEEP FUSION (FINANCIAL-NEWS-SEMANTIC-AUDIT) ===")
    print(df.to_string(index=False))
    return df


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 3000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(a)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(np.mean(a[idx] - b[idx]))
    diffs = np.array(diffs)
    p = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return float(np.mean(a - b)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), min(1.0, p)


def run_multibackbone_audit():
    master = pd.read_csv(MASTER_FILE)
    sem = pd.read_csv(SEMANTIC_FILE)
    para = pd.read_csv(PARAPHRASE_FILE)

    # Align master by row_id
    master = master.sort_values(["date", "symbol", "row_id"]).reset_index(drop=True)
    y = master["nextday_target"].to_numpy(dtype=np.int64)
    headlines = master["representative_headline"].fillna("").astype(str).tolist()
    row_id_to_idx = {int(rid): i for i, rid in enumerate(master["row_id"])}

    # Build paired EntitySwap vs Paraphrase dataframe for the 78 verified paraphrase rows
    sem_map = sem.set_index("row_id")
    paired = []
    for _, r in para.iterrows():
        rid = int(r["row_id"])
        if rid not in sem_map.index or rid not in row_id_to_idx:
            continue
        sr = sem_map.loc[rid]
        if isinstance(sr, pd.DataFrame):
            sr = sr.iloc[0]
        ent_hl = sr.get("entity_swap_headline")
        if pd.isna(ent_hl):
            continue
        paired.append({
            "row_id": rid,
            "fold": int(r["fold"]),
            "orig": str(r["original_headline"]),
            "para": str(r["paraphrase_final"]),
            "entity": str(ent_hl),
        })
    paired_df = pd.DataFrame(paired)
    print(f"\nPaired Entity vs Paraphrase rows: {len(paired_df)}")

    n = len(master)
    n_folds = 5
    init_tr = int(n * 0.50)
    fold_sz = (n - init_tr) // n_folds

    backtest_rows = []
    cf_rows = []

    for bkey, mname in BACKBONES.items():
        if bkey == "finbert":
            # Reuse cached clean FinBERT embeddings from data/processed for master
            t_npz = np.load(TEXT_FILE)
            x_text_cached = t_npz["X_text"]
            rids_cached = t_npz["row_ids"]
            emb_by_rid = {int(rid): x_text_cached[i] for i, rid in enumerate(rids_cached)}
            X_all = np.vstack([emb_by_rid[int(rid)] for rid in master["row_id"]]).astype(np.float32)
        else:
            X_all = encode_unique(headlines, mname)

        # Encode counterfactuals
        X_orig = encode_unique(paired_df["orig"].tolist(), mname)
        X_para = encode_unique(paired_df["para"].tolist(), mname)
        X_ent = encode_unique(paired_df["entity"].tolist(), mname)

        fold_probs = []
        fold_ys = []
        fold_models = {}

        for f in range(n_folds):
            te_start = init_tr + f * fold_sz
            te_end = n if f == n_folds - 1 else te_start + fold_sz
            tr_end = int(te_start * 0.85)
            X_tr, y_tr = X_all[:tr_end], y[:tr_end]
            X_va, y_va = X_all[tr_end:te_start], y[tr_end:te_start]
            X_te, y_te = X_all[te_start:te_end], y[te_start:te_end]

            best_c, best_auc, best_pipe = C_VALUES[0], -1.0, None
            for c in C_VALUES:
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=c, max_iter=1000, random_state=42)),
                ])
                pipe.fit(X_tr, y_tr)
                auc = roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1])
                if auc > best_auc:
                    best_auc, best_c, best_pipe = auc, c, pipe

            fold_models[f + 1] = best_pipe
            fold_probs.append(best_pipe.predict_proba(X_te)[:, 1])
            fold_ys.append(y_te)

        p_all = np.concatenate(fold_probs)
        y_all = np.concatenate(fold_ys)
        rng = np.random.default_rng(42)
        b_aucs = []
        for _ in range(2000):
            idx = rng.integers(0, len(y_all), size=len(y_all))
            if len(np.unique(y_all[idx])) > 1:
                b_aucs.append(roc_auc_score(y_all[idx], p_all[idx]))
        b_aucs = np.array(b_aucs)
        p_vs_half = float(min(1.0, 2.0 * min((b_aucs <= 0.5).mean(), (b_aucs >= 0.5).mean())))
        backtest_rows.append({
            "backbone": bkey,
            "model_name": mname,
            "n_test": int(len(y_all)),
            "roc_auc": float(roc_auc_score(y_all, p_all)),
            "accuracy": float(accuracy_score(y_all, (p_all >= 0.5).astype(int))),
            "ci_95_lower": float(np.percentile(b_aucs, 2.5)),
            "ci_95_upper": float(np.percentile(b_aucs, 97.5)),
            "bootstrap_p_vs_0_5": p_vs_half,
        })

        # Score counterfactuals using matching temporal fold model
        d_para, d_ent, fl_para, fl_ent = [], [], [], []
        for i, fnum in enumerate(paired_df["fold"]):
            pipe = fold_models.get(int(fnum), fold_models[1])
            po = pipe.predict_proba(X_orig[i:i + 1])[0, 1]
            pp = pipe.predict_proba(X_para[i:i + 1])[0, 1]
            pe = pipe.predict_proba(X_ent[i:i + 1])[0, 1]
            d_para.append(abs(pp - po))
            d_ent.append(abs(pe - po))
            fl_para.append(int((pp >= 0.5) != (po >= 0.5)))
            fl_ent.append(int((pe >= 0.5) != (po >= 0.5)))

        d_para = np.array(d_para)
        d_ent = np.array(d_ent)
        diff, lo, hi, pval = bootstrap_diff(d_ent, d_para)
        cf_rows.append({
            "backbone": bkey,
            "n_pairs": len(paired_df),
            "entity_mean_abs_delta": float(d_ent.mean()),
            "paraphrase_mean_abs_delta": float(d_para.mean()),
            "entity_flip_rate": float(np.mean(fl_ent)),
            "paraphrase_flip_rate": float(np.mean(fl_para)),
            "entity_minus_paraphrase": diff,
            "ci_95_lower": lo,
            "ci_95_upper": hi,
            "bootstrap_p": pval,
        })

    bt_df = pd.DataFrame(backtest_rows)
    cf_df = pd.DataFrame(cf_rows)
    bt_df.to_csv(OUT_RESULTS / "multibackbone_rolling_backtest.csv", index=False)
    cf_df.to_csv(OUT_AUDIT / "multibackbone_counterfactual_robustness.csv", index=False)

    print("\n=== MULTI-BACKBONE ROLLING BACKTEST ===")
    print(bt_df.to_string(index=False))
    print("\n=== MULTI-BACKBONE ENTITY VS PARAPHRASE COUNTERFACTUAL AUDIT ===")
    print(cf_df.to_string(index=False))


def main():
    deep_out = OUT_RESULTS / "deep_fusion_multiseed_balanced.csv"
    if not deep_out.exists():
        run_multiseed_deep_fusion()
    else:
        print("Reusing existing:", deep_out)
    run_multibackbone_audit()


if __name__ == "__main__":
    main()
