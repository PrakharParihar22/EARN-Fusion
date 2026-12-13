import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parent
S38 = ROOT / "outputs" / "step22"
S39 = ROOT / "outputs" / "step23"
OUT = ROOT / "outputs" / "step24"
OUT.mkdir(parents=True, exist_ok=True)

BACKBONES = {
    "finbert": "ProsusAI/finbert",
    "distilbert": "distilbert-base-uncased",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return (summed / counts).cpu().numpy()


def encode_texts(texts: list[str], model_name: str, max_length: int = 64, batch_size: int = 64) -> np.ndarray:
    print(f"Encoding {len(texts)} texts with {model_name} (max_length={max_length})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True)
    model.eval()
    embs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = model(**enc)
            if "finbert" in model_name.lower() or "distilbert" in model_name.lower():
                pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            else:
                pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            embs.append(pooled.astype(np.float32))
    return np.vstack(embs)


def score_finbert_sentiment(texts: list[str], batch_size: int = 64) -> np.ndarray:
    model_name = "ProsusAI/finbert"
    print(f"Scoring FinBERT sentiment on {len(texts)} texts...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
    model.eval()
    probs_all = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
            probs_all.append(probs)
    return np.vstack(probs_all)


def build_market_sequences(events: pd.DataFrame, prices: pd.DataFrame, seq_len: int = 20):
    prices = prices.sort_values(["symbol", "date"]).copy()
    feat_cols = ["split_corrected_return", "raw_return", "vendor_adjusted_return"]
    # Build stationary daily price features matching market-only rigor
    g = prices.groupby("symbol")
    prices["hl_range"] = (prices["high"] - prices["low"]) / prices["close"].replace(0, np.nan)
    prices["oc_return"] = (prices["close"] - prices["open"]) / prices["open"].replace(0, np.nan)
    vol_ma = g["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    prices["vol_rel20"] = np.log1p(prices["volume"] / vol_ma.replace(0, np.nan))
    seq_features = ["split_corrected_return", "hl_range", "oc_return", "vol_rel20"]

    by_sym = {
        s: grp.sort_values("date").reset_index(drop=True)
        for s, grp in prices.groupby("symbol")
    }

    n = len(events)
    X_seq = np.zeros((n, seq_len, len(seq_features)), dtype=np.float32)
    valid_seq = np.zeros(n, dtype=bool)
    for idx, (_, ev) in enumerate(events.iterrows()):
        stock = by_sym.get(ev["symbol"])
        if stock is None:
            continue
        match = stock.index[stock["date"] == ev["entry_date"]]
        if len(match) != 1:
            continue
        pos = int(match[0])
        if pos + 1 < seq_len:
            continue
        window = stock.iloc[pos - seq_len + 1: pos + 1][seq_features].to_numpy(dtype=np.float32)
        if np.isnan(window).any():
            window = np.nan_to_num(window, nan=0.0)
        X_seq[idx] = window
        valid_seq[idx] = True
    return X_seq, valid_seq, seq_features


def main():
    events = pd.read_csv(S39 / "audited_news_aligned_events.csv")
    news = pd.read_csv(S38 / "all_news_classified_2017_2020.csv")
    prices = pd.read_csv(S38 / "news_universe_prices_clean.csv", low_memory=False)

    events["entry_date"] = pd.to_datetime(events["entry_date"])
    events["event_date"] = pd.to_datetime(events["event_date"])
    news["publish_date"] = pd.to_datetime(news["publish_date"])
    prices["date"] = pd.to_datetime(prices["date"])

    # Identify all news rows linked within 30d strictly before entry_date
    linked_idx = set()
    by_sym = {s: grp for s, grp in news.groupby("symbol")}
    event_links = []
    for ev_i, ev in events.iterrows():
        sub = by_sym.get(ev["symbol"])
        if sub is None:
            event_links.append([])
            continue
        cutoff = ev["entry_date"]
        lower = cutoff - pd.Timedelta(days=30)
        m = sub[(sub["publish_date"] >= lower) & (sub["publish_date"] < cutoff)]
        idxs = m.index.tolist()
        linked_idx.update(idxs)
        event_links.append(idxs)

    linked_list = sorted(linked_idx)
    idx_to_pos = {orig_i: p for p, orig_i in enumerate(linked_list)}
    sub_news = news.loc[linked_list].reset_index(drop=True)
    titles = sub_news["title"].fillna("").astype(str).tolist()
    title_leads = [
        f"{t}. {str(m)[:350]}"
        for t, m in zip(sub_news["title"].fillna(""), sub_news["maintext"].fillna(""))
    ]

    # Encode with all 3 backbones
    emb_dict = {}
    for key, model_name in BACKBONES.items():
        emb_dict[f"{key}_title"] = encode_texts(titles, model_name, max_length=64)
    emb_dict["finbert_lead"] = encode_texts(title_leads, BACKBONES["finbert"], max_length=128)
    sent_probs = score_finbert_sentiment(titles)  # shape (N_news, 3): pos, neg, neu

    # Aggregate embeddings per event under different relevance & window regimes
    regimes = [
        ("all_30d", 30, {"DIRECT", "INDIRECT", "IRRELEVANT", "UNCERTAIN"}),
        ("relevant_30d", 30, {"DIRECT", "INDIRECT"}),
        ("direct_30d", 30, {"DIRECT"}),
        ("all_7d", 7, {"DIRECT", "INDIRECT", "IRRELEVANT", "UNCERTAIN"}),
        ("direct_7d", 7, {"DIRECT"}),
    ]

    save_payload = {}
    n_events = len(events)
    news_pub = sub_news["publish_date"].to_numpy(dtype="datetime64[ns]")
    news_lbl = sub_news["predicted_label"].to_numpy()

    for reg_name, win_days, allowed_lbls in regimes:
        has_flag = np.zeros(n_events, dtype=bool)
        sent_agg = np.zeros((n_events, 3), dtype=np.float32)
        emb_aggs = {
            bkey: np.zeros((n_events, mat.shape[1]), dtype=np.float32)
            for bkey, mat in emb_dict.items()
        }
        for ev_i, idxs in enumerate(event_links):
            if not idxs:
                continue
            cutoff = np.datetime64(events.iloc[ev_i]["entry_date"].to_datetime64())
            lower = cutoff - np.timedelta64(win_days, "D")
            sel_pos = [
                idx_to_pos[orig_i]
                for orig_i in idxs
                if (news_pub[idx_to_pos[orig_i]] >= lower)
                and (news_lbl[idx_to_pos[orig_i]] in allowed_lbls)
            ]
            if not sel_pos:
                continue
            has_flag[ev_i] = True
            sent_agg[ev_i] = sent_probs[sel_pos].mean(axis=0)
            for bkey, mat in emb_dict.items():
                emb_aggs[bkey][ev_i] = mat[sel_pos].mean(axis=0)

        save_payload[f"{reg_name}_has_news"] = has_flag
        save_payload[f"{reg_name}_sentiment"] = sent_agg
        for bkey, arr in emb_aggs.items():
            save_payload[f"{reg_name}_{bkey}"] = arr

    X_seq, valid_seq, seq_features = build_market_sequences(events, prices, seq_len=20)
    save_payload["X_market_seq"] = X_seq
    save_payload["valid_seq"] = valid_seq
    save_payload["seq_features"] = np.array(seq_features)
    save_payload["y"] = events["post_event_direction"].to_numpy(dtype=np.int64)
    save_payload["splits"] = events["split"].to_numpy(dtype=str)
    save_payload["symbols"] = events["symbol"].to_numpy(dtype=str)
    save_payload["entry_dates"] = events["entry_date"].dt.strftime("%Y-%m-%d").to_numpy(dtype=str)

    np.savez_compressed(OUT / "multibackbone_event_features.npz", **save_payload)
    print("Saved:", OUT / "multibackbone_event_features.npz")
    for reg_name, _, _ in regimes:
        print(f"  {reg_name}: {int(save_payload[f'{reg_name}_has_news'].sum())} events with news")


if __name__ == "__main__":
    main()
