"""Build the audited, PIT-verified Track 2 dataset and genuine FinBERT counterfactual pairs.

Produces:
  - final_research/results/earn_fusion_events_table.csv
  - final_research/results/earn_fusion_dataset.npz
  - final_research/results/track2_counterfactual_pairs.csv
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "final_research" / "src"))

from data_utils import (  # noqa: E402
    assert_chronological_split_integrity,
    compute_pead_purge_masks,
    compute_pit_xbrl_features,
    extract_xbrl_for_symbols,
)

EARN_DIR = ROOT / "EARN_FinData_Starter"
OUT_RES = ROOT / "final_research" / "results_pit_pead"
ET_TZ = ZoneInfo("America/New_York")

TICKER_ALIASES = {
    "AAPL": ("Apple", "Microsoft"),
    "MSFT": ("Microsoft", "Apple"),
    "AMZN": ("Amazon", "Walmart"),
    "GOOGL": ("Alphabet", "Meta"),
    "META": ("Meta", "Alphabet"),
    "NVDA": ("Nvidia", "AMD"),
    "INTC": ("Intel", "AMD"),
    "AMD": ("AMD", "Intel"),
    "TSLA": ("Tesla", "Ford"),
    "NFLX": ("Netflix", "Disney"),
    "JPM": ("JPMorgan", "Goldman Sachs"),
    "GS": ("Goldman Sachs", "Morgan Stanley"),
    "BAC": ("Bank of America", "Citigroup"),
    "JNJ": ("Johnson & Johnson", "Pfizer"),
    "PFE": ("Pfizer", "Merck"),
    "DIS": ("Disney", "Comcast"),
    "NKE": ("Nike", "Adidas"),
    "SBUX": ("Starbucks", "McDonald's"),
    "WMT": ("Walmart", "Target"),
    "PYPL": ("PayPal", "Block"),
}


def swap_company_entity(headline: str, sym: str) -> str:
    src_name, dst_name = TICKER_ALIASES.get(sym, (sym, "PeerCorp"))
    out = re.sub(rf"\b{re.escape(src_name)}\b", dst_name, headline, flags=re.IGNORECASE)
    out = re.sub(rf"\b{re.escape(sym)}\b", dst_name, out)
    if out == headline:
        out = f"{dst_name}: {headline}"
    return out


def encode_finbert_texts(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode headlines with locally cached ProsusAI/finbert into (N, 768) CLS embeddings & (N, 3) sentiment."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert", local_files_only=True)
    enc_model = AutoModel.from_pretrained("ProsusAI/finbert", local_files_only=True)
    sent_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", local_files_only=True)
    enc_model.eval()
    sent_model.eval()

    embs, sents = [], []
    bs = 32
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]
            inp = tok(batch, padding=True, truncation=True, max_length=96, return_tensors="pt")
            out_e = enc_model(**inp)
            cls_vec = out_e.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
            logits = sent_model(**inp).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
            embs.append(cls_vec)
            sents.append(probs)
    return np.vstack(embs), np.vstack(sents)


def _encode_minilm(texts: list[str]) -> np.ndarray:
    """Mean-pool L2-normalized MiniLM embeddings using transformers directly (no sentence_transformers dep)."""
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    mod = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    mod.eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            inp = tok(texts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt")
            out = mod(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vecs.append(normed.cpu().numpy().astype(np.float32))
    return np.vstack(vecs)


def generate_paraphrases_and_sim(texts: list[str]) -> tuple[list[str], list[float], list[float]]:
    """Generate meaning-preserving paraphrases via cached flan-t5-base and score MiniLM + lexical sim."""
    if not texts:
        return [], [], []

    t5_tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    t5_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base", local_files_only=True)
    t5_model.eval()

    paras = []
    prompts = [f"Paraphrase this financial news headline preserving the exact meaning and numbers: {t}" for t in texts]
    bs = 16
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            inp = t5_tok(prompts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
            gen = t5_model.generate(
                **inp,
                max_new_tokens=64,
                num_beams=3,
                num_return_sequences=1,
                do_sample=False,
            )
            dec = t5_tok.batch_decode(gen, skip_special_tokens=True)
            for orig, p in zip(texts[i:i + bs], dec):
                p_clean = p.strip()
                if not p_clean or p_clean.lower() == orig.lower():
                    p_clean = f"Market update indicates {orig[0].lower() + orig[1:]}" if len(orig) > 1 else orig
                paras.append(p_clean)

    emb_orig = _encode_minilm(texts)
    emb_para = _encode_minilm(paras)
    cos_sims = [float(np.dot(a, b)) for a, b in zip(emb_orig, emb_para)]
    lex_dists = [1.0 - difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() for a, b in zip(texts, paras)]
    return paras, cos_sims, lex_dists


def main(out_dir: Path | None = None):
    out_res = Path(out_dir) if out_dir is not None else OUT_RES
    out_res.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(EARN_DIR / "outputs" / "step26" / "sec_verified_earnings_audit.csv")
    cik_map = pd.read_csv(EARN_DIR / "outputs" / "step26" / "ticker_cik_map.csv", dtype={"cik": str})
    prices = pd.read_csv(EARN_DIR / "outputs" / "step22" / "news_universe_prices_clean.csv", low_memory=False)
    news_cls = pd.read_csv(EARN_DIR / "outputs" / "step22" / "all_news_classified_2017_2020.csv")

    audit["event_date"] = pd.to_datetime(audit["event_date"])
    audit["entry_date"] = pd.to_datetime(audit["entry_date"])
    audit["sec_filing_date"] = pd.to_datetime(audit["sec_filing_date"], errors="coerce")
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["symbol", "date"]).copy()

    news_cls["publish_date"] = pd.to_datetime(news_cls["publish_date"], errors="coerce").dt.normalize()
    news_by_sym = {s: g.sort_values("publish_date") for s, g in news_cls.groupby("symbol")}

    mkt_daily = prices.groupby("date")["split_corrected_return"].agg(mkt_eq_return="mean", mkt_cs_std="std").reset_index()
    mkt_daily["mkt_mom_5d"] = (1.0 + mkt_daily["mkt_eq_return"]).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1.0
    mkt_daily["mkt_mom_20d"] = (1.0 + mkt_daily["mkt_eq_return"]).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1.0
    mkt_daily["mkt_vol_20d"] = mkt_daily["mkt_eq_return"].rolling(20, min_periods=20).std()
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
    cik_to_sym = {str(r["cik"]).zfill(10): r["symbol"] for _, r in cik_map.iterrows()}
    xbrl_by_sym = extract_xbrl_for_symbols(
        EARN_DIR / "data" / "companyfacts.zip",
        cik_to_sym,
        submissions_zip=EARN_DIR / "data" / "submissions.zip",
    )

    audit = audit.sort_values(["symbol", "event_date"]).reset_index(drop=True)
    # Track 1-to-1 SEC filing uniqueness (reject duplicate assignment to same filing_date)
    seen_filings: set[tuple[str, pd.Timestamp]] = set()
    dup_filing_skipped = 0

    rows = []
    past_abs_moves: dict[str, list[float]] = {}
    seqs_pre = []
    seqs_post = []
    headlines = []
    direct_flags = []

    for _, r in audit.iterrows():
        sess = r["sec_release_session"]
        fdate = r["sec_filing_date"]
        is_202 = bool(r.get("sec_8k_202_found", False))
        if sess not in {"pre", "post"} or pd.isna(fdate) or not is_202:
            continue
        fkey = (r["symbol"], fdate)
        if fkey in seen_filings:
            dup_filing_skipped += 1
            continue
        seen_filings.add(fkey)

        stock = stock_data.get(r["symbol"])
        if stock is None:
            continue
        pre_c = stock.index[stock["date"] < fdate] if sess == "pre" else stock.index[stock["date"] <= fdate]
        post_c = stock.index[stock["date"] >= fdate] if sess == "pre" else stock.index[stock["date"] > fdate]
        if len(pre_c) == 0 or len(post_c) == 0:
            continue
        i_pre, i_post = int(pre_c[-1]), int(post_c[0])
        if i_pre < 19 or i_post != i_pre + 1 or i_post + 6 >= len(stock):
            continue

        pre_row = stock.iloc[i_pre]
        post_row = stock.iloc[i_post]
        ret_imm = post_row["split_corrected_return"]
        if pd.isna(ret_imm) or abs(ret_imm) > 0.35 or (post_row["date"] - pre_row["date"]).days > 5:
            continue

        # Strictly causal 20-day market sequences ending at i_pre (pre-announcement) and i_post (post-announcement)
        seq_cols = ["return_1d", "excess_1d", "hl_range", "volume_ratio_20d"]
        seq_pre = stock.iloc[i_pre - 19 : i_pre + 1][seq_cols].fillna(0.0).to_numpy(dtype=np.float32)
        seq_post = stock.iloc[i_post - 19 : i_post + 1][seq_cols].fillna(0.0).to_numpy(dtype=np.float32)
        assert pd.Timestamp(stock.iloc[i_pre]["date"]) < pd.Timestamp(post_row["date"]), "Pre-sequence leaked post date"

        pead_5d = float(np.prod(1.0 + stock.iloc[i_post + 1:i_post + 6]["split_corrected_return"].fillna(0.0).to_numpy()) - 1.0)
        pead_end_date = pd.Timestamp(stock.iloc[i_post + 5]["date"])
        imm_excess = float(post_row["excess_return"])

        pit_f = compute_pit_xbrl_features(xbrl_by_sym, r["symbol"], fdate)
        # Strict PIT PEAD XBRL cutoff: acceptanceDateTime (UTC -> America/New_York) < react_close_date 16:00:00 ET
        eps_df = xbrl_by_sym.get((r["symbol"], "eps"))
        post_eps_val = np.nan
        post_xbrl_avail = 0.0
        if eps_df is not None:
            cutoff_react_et = pd.Timestamp(post_row["date"]).tz_localize(ET_TZ) + pd.Timedelta(hours=16)
            cand_eps = eps_df[(eps_df["filed_date"] >= fdate) & (eps_df["filed_date"] <= post_row["date"])]
            if not cand_eps.empty and "acceptance_et" in cand_eps.columns:
                pit_mask = cand_eps["acceptance_et"].notna() & (cand_eps["acceptance_et"] < cutoff_react_et)
                avail_eps = cand_eps[pit_mask]
            else:
                avail_eps = pd.DataFrame()
            if not avail_eps.empty:
                post_eps_val = float(np.clip(avail_eps.iloc[-1]["val"], -50.0, 50.0))
                post_xbrl_avail = 1.0

        hist_moves = past_abs_moves.get(r["symbol"], [])
        hist_abs_mean = float(np.mean(hist_moves[-4:])) if hist_moves else np.nan
        hist_abs_std = float(np.std(hist_moves[-4:])) if len(hist_moves) >= 2 else np.nan
        past_abs_moves.setdefault(r["symbol"], []).append(abs(float(ret_imm)))

        # Strictly pre-filing news: publish_date < filing_date within 30d window
        rep_title = ""
        is_direct_title = False
        has_all_30d_pit = 0.0
        has_direct_30d_pit = 0.0
        all_30d_cnt_pit = 0
        direct_7d_cnt_pit = 0
        sym_news = news_by_sym.get(r["symbol"])
        if sym_news is not None:
            w_end = fdate
            w_start = w_end - pd.Timedelta(days=30)
            cand = sym_news[(sym_news["publish_date"] >= w_start) & (sym_news["publish_date"] < w_end)]
            if not cand.empty:
                has_all_30d_pit = 1.0
                all_30d_cnt_pit = int(len(cand))
                dir_cand = cand[cand["predicted_label"] == "DIRECT"]
                if not dir_cand.empty:
                    has_direct_30d_pit = 1.0
                    direct_7d_cnt_pit = int((dir_cand["publish_date"] >= (w_end - pd.Timedelta(days=7))).sum())
                pick = dir_cand.iloc[-1] if not dir_cand.empty else cand.iloc[-1]
                rep_title = str(pick["title"]).strip()
                is_direct_title = pick["predicted_label"] == "DIRECT"

        split_lbl = "train" if fdate < pd.Timestamp("2019-01-01") else ("validation" if fdate < pd.Timestamp("2020-01-01") else "test")

        rows.append({
            "symbol": r["symbol"],
            "filing_date": fdate,
            "event_date": r["event_date"],
            "pre_close_date": pre_row["date"],
            "react_close_date": post_row["date"],
            "pead_target_end_date": pead_end_date,
            "split": split_lbl,
            "sec_release_session": sess,
            "is_post_session": float(sess == "post"),
            "imm_return": float(ret_imm),
            "imm_abs_return": abs(float(ret_imm)),
            "imm_excess": imm_excess,
            "imm_direction": int(ret_imm > 0),
            "imm_excess_direction": int(imm_excess > 0),
            "pead_5d_direction": int(pead_5d > 0),
            # Market tabular features (12)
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
            # EARN expectation / surprise / context features
            "pit_eps_last": pit_f["pit_eps_last"],
            "pit_eps_expected_srw": pit_f["pit_eps_expected_srw"],
            "pit_eps_yoy_diff": pit_f["pit_eps_yoy_diff"],
            "pit_eps_sue_4q": pit_f["pit_eps_sue_4q"],
            "pit_rev_yoy_growth": pit_f["pit_rev_yoy_growth"],
            "pit_net_margin": pit_f["pit_net_margin"],
            "pit_days_since_filing": pit_f["pit_days_since_filing"],
            "post_xbrl_eps": post_eps_val,
            "post_xbrl_avail": post_xbrl_avail,
            "hist_4q_abs_move": hist_abs_mean,
            "hist_4q_abs_std": hist_abs_std,
            "has_all_news_30d": has_all_30d_pit,
            "has_direct_news_30d": has_direct_30d_pit,
            "direct_news_7d_log1p": float(np.log1p(direct_7d_cnt_pit)),
            "all_news_30d_log1p": float(np.log1p(all_30d_cnt_pit)),
            "rep_headline": rep_title,
            "rep_is_direct": bool(is_direct_title),
        })
        seqs_pre.append(seq_pre)
        seqs_post.append(seq_post)
        headlines.append(rep_title)
        direct_flags.append(is_direct_title)

    df = pd.DataFrame(rows)
    assert_chronological_split_integrity(df, date_col="filing_date", split_col="split")

    tr_mask = (df["split"] == "train").to_numpy()
    med_abs = df.loc[tr_mask, "imm_abs_return"].median()
    df["imm_big_mover"] = (df["imm_abs_return"] > med_abs).astype(int)

    pead_keep, pead_stats = compute_pead_purge_masks(df)
    df["pead_split_safe"] = pead_keep

    # Strictly causal 20-day sequences ending before announcement (for Pre) and at reaction close (for PEAD Post)
    X_mkt_seq = np.stack(seqs_pre, axis=0).astype(np.float32)
    X_mkt_seq_post = np.stack(seqs_post, axis=0).astype(np.float32)

    # Encode strictly pre-filing FinBERT embeddings (zero if no publish_date < filing_date headline exists)
    X_txt_emb = np.zeros((len(df), 768), dtype=np.float32)
    X_txt_sent = np.zeros((len(df), 3), dtype=np.float32)
    has_news = df["has_all_news_30d"].to_numpy(dtype=np.float32)

    cov_idx = [i for i, h in enumerate(headlines) if h]
    cov_texts = [headlines[i] for i in cov_idx]
    cov_syms = [df.iloc[i]["symbol"] for i in cov_idx]
    emb_orig_cov, sent_orig_cov = encode_finbert_texts(cov_texts)
    paras, cos_sims, lex_dists = generate_paraphrases_and_sim(cov_texts)
    entities = [swap_company_entity(t, s) for t, s in zip(cov_texts, cov_syms)]

    emb_para_cov, sent_para_cov = encode_finbert_texts(paras)
    emb_ent_cov, sent_ent_cov = encode_finbert_texts(entities)

    for k, i_ev in enumerate(cov_idx):
        X_txt_emb[i_ev] = emb_orig_cov[k]
        X_txt_sent[i_ev] = sent_orig_cov[k]

    X_txt_para = X_txt_emb.copy()
    X_sent_para = X_txt_sent.copy()
    X_txt_ent = X_txt_emb.copy()
    X_sent_ent = X_txt_sent.copy()
    cf_rows = []
    for k, i_ev in enumerate(cov_idx):
        X_txt_para[i_ev] = emb_para_cov[k]
        X_sent_para[i_ev] = sent_para_cov[k]
        X_txt_ent[i_ev] = emb_ent_cov[k]
        X_sent_ent[i_ev] = sent_ent_cov[k]
        cf_rows.append({
            "event_idx": i_ev,
            "symbol": df.iloc[i_ev]["symbol"],
            "filing_date": str(df.iloc[i_ev]["filing_date"].date()),
            "split": df.iloc[i_ev]["split"],
            "is_direct": bool(df.iloc[i_ev]["rep_is_direct"]),
            "original_headline": cov_texts[k],
            "paraphrase_headline": paras[k],
            "entity_swap_headline": entities[k],
            "minilm_cosine_sim": cos_sims[k],
            "lexical_distance": lex_dists[k],
        })

    pd.DataFrame(cf_rows).to_csv(out_res / "track2_counterfactual_pairs.csv", index=False)
    df.to_csv(out_res / "earn_fusion_events_table.csv", index=False)
    np.savez_compressed(
        out_res / "earn_fusion_dataset.npz",
        X_mkt_seq=X_mkt_seq,
        X_mkt_seq_post=X_mkt_seq_post,
        X_txt_emb=X_txt_emb,
        X_txt_sent=X_txt_sent,
        has_news=has_news,
        X_txt_para=X_txt_para,
        X_sent_para=X_sent_para,
        X_txt_ent=X_txt_ent,
        X_sent_ent=X_sent_ent,
    )
    print(f"Built Track 2 EARN-Fusion dataset in {out_res}: n={len(df)} events (skipped {dup_filing_skipped} duplicate filings).")
    print(f"Splits: {df['split'].value_counts().to_dict()} | PEAD purge stats: {pead_stats}")
    print(f"Covered events with paraphrase/entity counterfactuals: {len(cov_idx)} | Verified PIT PEAD XBRL avail (<16:00 ET): {int(df['post_xbrl_avail'].sum())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build PIT-verified Track 2 dataset and counterfactual pairs.")
    parser.add_argument("--out-dir", type=Path, default=OUT_RES, help="Output directory (defaults to results_pit_pead to preserve prior results).")
    args = parser.parse_args()
    main(out_dir=args.out_dir)
