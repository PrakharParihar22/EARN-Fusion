"""Pure PyTorch + FinBERT inference engine for EARN-Fusion live demo & counterfactual testing."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "final_research" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_utils import train_only_impute_and_scale  # noqa: E402
from earn_fusion import EARNFusionClassifier  # noqa: E402

FR_DIR = ROOT / "final_research"
FR_RES = FR_DIR / "results"
FR_MOD = FR_DIR / "models"
FR_RES_PIT = FR_DIR / "results_pit_pead"
FR_MOD_PIT = FR_DIR / "models_pit_pead"
FR_FIG = FR_DIR / "figures"
STEP30_CLEAN = ROOT / "EARN_FinData_Starter" / "outputs" / "step30" / "scaled_and_selective_accuracy_CLEAN_1TO1.csv"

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

TARGETS = [
    ("Immediate_BigMover_Volatility", "imm_big_mover", False, "Volatility Jump (|ret| > 2.66% Med)"),
    ("Immediate_Direction", "imm_direction", False, "Immediate Earnings Direction (Up)"),
    ("Immediate_Excess_Direction", "imm_excess_direction", False, "Excess Direction vs. Market (Up)"),
    ("PEAD_5d_Direction", "pead_5d_direction", True, "5-Day Post-Earnings Drift (Up)"),
]

MODEL_VARIANTS = [
    "9_Full_With_CF_Consistency",
    "8_Full_No_CF_Consistency",
]


def _fit_impute_scale(X: np.ndarray, tr_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scaled, med, mean, std = train_only_impute_and_scale(X, tr_mask)
    return scaled, np.asarray(med).ravel(), np.asarray(mean).ravel(), np.asarray(std).ravel()


def _apply_impute_scale(row_vec: np.ndarray, med: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = row_vec.astype(np.float32).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        x[bad] = med[bad]
    return ((x - mean) / std).astype(np.float32)


class EARNFusionEngine:
    """Loads audited Item 2.02 events, exact train-only scalers, checkpoints, and cached FinBERT."""

    def __init__(self, use_pit_pead: bool = True) -> None:
        self._fb_lock = threading.Lock()
        self._fb_tok = None
        self._fb_enc = None
        self._fb_sent = None

        res_dir = FR_RES_PIT if (use_pit_pead and (FR_RES_PIT / "earn_fusion_events_table.csv").exists()) else FR_RES
        self.res_dir = res_dir
        self.df = pd.read_csv(res_dir / "earn_fusion_events_table.csv")
        self.npz = np.load(res_dir / "earn_fusion_dataset.npz")
        self.cf_pairs = pd.read_csv(res_dir / "track2_counterfactual_pairs.csv")
        sel_p = res_dir / "earn_fusion_selective_curves.csv"
        self.sel_curves = pd.read_csv(sel_p if sel_p.exists() else FR_RES / "earn_fusion_selective_curves.csv")
        self.cf_by_event = {int(r["event_idx"]): r for _, r in self.cf_pairs.iterrows()}

        tr_all = (self.df["split"] == "train").to_numpy()
        _, self.mkt_tab_med, self.mkt_tab_mean, self.mkt_tab_std = _fit_impute_scale(
            self.df[MKT_TAB_COLS].to_numpy(dtype=np.float32), tr_all
        )
        seq_pre = np.nan_to_num(self.npz["X_mkt_seq"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self.seq_pre_mean = seq_pre[tr_all].mean(axis=(0, 1), keepdims=True)
        self.seq_pre_std = seq_pre[tr_all].std(axis=(0, 1), keepdims=True) + 1e-6

        seq_post = np.nan_to_num(self.npz["X_mkt_seq_post"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self.seq_post_mean = seq_post[tr_all].mean(axis=(0, 1), keepdims=True)
        self.seq_post_std = seq_post[tr_all].std(axis=(0, 1), keepdims=True) + 1e-6

        txt_emb_raw = self.npz["X_txt_emb"].astype(np.float32)
        self.txt_mean = txt_emb_raw[tr_all].mean(axis=0, keepdims=True)
        self.txt_std = txt_emb_raw[tr_all].std(axis=0, keepdims=True) + 1e-6

        _, self.exp_med, self.exp_mean, self.exp_std = _fit_impute_scale(
            self.df[EXP_COLS].to_numpy(dtype=np.float32), tr_all
        )

        rep_raw = np.column_stack([
            self.df["imm_return"].to_numpy(dtype=np.float32),
            self.df["imm_abs_return"].to_numpy(dtype=np.float32),
            self.df["post_xbrl_eps"].fillna(0.0).to_numpy(dtype=np.float32)
            - self.df["pit_eps_expected_srw"].fillna(0.0).to_numpy(dtype=np.float32),
        ])
        _, self.rep_med, self.rep_mean, self.rep_std = _fit_impute_scale(rep_raw, tr_all)

        _, self.ctx_med, self.ctx_mean, self.ctx_std = _fit_impute_scale(
            self.df[CTX_COLS_BASE].to_numpy(dtype=np.float32), tr_all
        )

        self.models: dict[tuple[str, str], EARNFusionClassifier] = {}
        for t_name, _, is_post_mode, _ in TARGETS:
            for m_name in MODEL_VARIANTS:
                pit_ckpt = FR_MOD_PIT / f"{t_name}_{m_name}_seed42.pt"
                ckpt_path = pit_ckpt if (use_pit_pead and is_post_mode and pit_ckpt.exists()) else (FR_MOD / f"{t_name}_{m_name}_seed42.pt")
                if not ckpt_path.exists():
                    continue
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                mod = EARNFusionClassifier(**ck["model_cfg"])
                mod.load_state_dict(ck["state_dict"])
                mod.eval()
                self.models[(t_name, m_name)] = mod

        self.thresholds: dict[tuple[str, str, float], float] = {}
        for _, r in self.sel_curves.iterrows():
            self.thresholds[(str(r["target"]), str(r["model"]), float(r["requested_coverage"]))] = float(
                r["calibration_threshold"]
            )

    def _ensure_finbert(self) -> None:
        if self._fb_tok is not None:
            return
        with self._fb_lock:
            if self._fb_tok is not None:
                return
            self._fb_tok = AutoTokenizer.from_pretrained("ProsusAI/finbert", local_files_only=True)
            self._fb_enc = AutoModel.from_pretrained("ProsusAI/finbert", local_files_only=True)
            self._fb_sent = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", local_files_only=True)
            self._fb_enc.eval()
            self._fb_sent.eval()

    def encode_headline(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        clean = (text or "").strip()
        if not clean:
            return np.zeros((768,), dtype=np.float32), np.zeros((3,), dtype=np.float32)
        self._ensure_finbert()
        with torch.no_grad():
            inp = self._fb_tok([clean], padding=True, truncation=True, max_length=96, return_tensors="pt")
            cls_vec = self._fb_enc(**inp).last_hidden_state[0, 0, :].cpu().numpy().astype(np.float32)
            probs = torch.softmax(self._fb_sent(**inp).logits[0], dim=-1).cpu().numpy().astype(np.float32)
        return cls_vec, probs

    def list_events(self, split: str = "test", only_covered: bool = False) -> list[dict[str, Any]]:
        sub = self.df.copy()
        sub["event_idx"] = sub.index.astype(int)
        if split and split != "all":
            sub = sub[sub["split"] == split]
        if only_covered:
            sub = sub[sub["event_idx"].isin(self.cf_by_event.keys())]
        sub = sub.sort_values(["filing_date", "symbol"], ascending=[False, True])

        out = []
        for _, r in sub.iterrows():
            idx = int(r["event_idx"])
            cf_r = self.cf_by_event.get(idx)
            out.append({
                "event_idx": idx,
                "symbol": str(r["symbol"]),
                "filing_date": str(r["filing_date"]),
                "session": str(r["sec_release_session"]),
                "has_news": bool(int(self.npz["has_news"][idx])),
                "is_direct": bool(int(r.get("rep_is_direct", 0))) if pd.notna(r.get("rep_is_direct")) else False,
                "headline": str(cf_r["original_headline"]) if cf_r is not None else (
                    str(r["rep_headline"]) if pd.notna(r.get("rep_headline")) else ""
                ),
                "paraphrase_headline": str(cf_r["paraphrase_headline"]) if cf_r is not None else "",
                "entity_swap_headline": str(cf_r["entity_swap_headline"]) if cf_r is not None else "",
                "imm_return": None if pd.isna(r["imm_return"]) else round(float(r["imm_return"]), 5),
            })
        return out

    def get_event_features(self, event_idx: int) -> dict[str, Any]:
        r = self.df.iloc[event_idx]
        cf_r = self.cf_by_event.get(event_idx)
        headline = (
            str(cf_r["original_headline"])
            if cf_r is not None
            else (str(r["rep_headline"]) if pd.notna(r.get("rep_headline")) else "")
        )
        return {
            "event_idx": int(event_idx),
            "symbol": str(r["symbol"]),
            "filing_date": str(r["filing_date"]),
            "split": str(r["split"]),
            "session": str(r["sec_release_session"]),
            "is_post_session": int(r["is_post_session"]),
            "headline": headline,
            "paraphrase_headline": str(cf_r["paraphrase_headline"]) if cf_r is not None else "",
            "entity_swap_headline": str(cf_r["entity_swap_headline"]) if cf_r is not None else "",
            "has_news": int(self.npz["has_news"][event_idx]),
            "market": {c: (0.0 if pd.isna(r[c]) else float(r[c])) for c in MKT_TAB_COLS},
            "expectation": {c: (None if pd.isna(r[c]) else float(r[c])) for c in EXP_COLS},
            "context": {c: (None if pd.isna(r[c]) else float(r[c])) for c in CTX_COLS_BASE},
            "reported": {
                "imm_return": 0.0 if pd.isna(r["imm_return"]) else float(r["imm_return"]),
                "imm_abs_return": 0.0 if pd.isna(r["imm_abs_return"]) else float(r["imm_abs_return"]),
                "post_xbrl_surprise": float(
                    (0.0 if pd.isna(r["post_xbrl_eps"]) else r["post_xbrl_eps"])
                    - (0.0 if pd.isna(r["pit_eps_expected_srw"]) else r["pit_eps_expected_srw"])
                ),
            },
            "actual_outcomes": {
                "Immediate_BigMover_Volatility": int(r["imm_big_mover"]),
                "Immediate_Direction": int(r["imm_direction"]),
                "Immediate_Excess_Direction": int(r["imm_excess_direction"]),
                "PEAD_5d_Direction": int(r["pead_5d_direction"]),
                "imm_return": None if pd.isna(r["imm_return"]) else float(r["imm_return"]),
                "imm_excess": None if pd.isna(r["imm_excess"]) else float(r["imm_excess"]),
                "pead_split_safe": bool(r["pead_split_safe"]),
            },
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        event_idx = int(payload.get("event_idx", 1542))
        r = self.df.iloc[event_idx]

        mkt_ov = payload.get("market") or {}
        mkt_raw = np.array(
            [float(mkt_ov.get(c, 0.0 if pd.isna(r[c]) else r[c])) for c in MKT_TAB_COLS],
            dtype=np.float32,
        )
        x_mkt_tab = torch.tensor(
            _apply_impute_scale(mkt_raw, self.mkt_tab_med, self.mkt_tab_mean, self.mkt_tab_std)[None, :],
            dtype=torch.float32,
        )

        exp_ov = payload.get("expectation") or {}
        exp_vals = []
        for c in EXP_COLS:
            v = exp_ov.get(c, r[c])
            exp_vals.append(np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))
        exp_scaled = _apply_impute_scale(np.array(exp_vals, dtype=np.float32), self.exp_med, self.exp_mean, self.exp_std)
        x_exp = torch.tensor(np.hstack([exp_scaled, [0.0]]).astype(np.float32)[None, :], dtype=torch.float32)

        ctx_ov = payload.get("context") or {}
        ctx_vals = []
        for c in CTX_COLS_BASE:
            v = ctx_ov.get(c, r[c])
            ctx_vals.append(np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))
        ctx_scaled = _apply_impute_scale(np.array(ctx_vals, dtype=np.float32), self.ctx_med, self.ctx_mean, self.ctx_std)

        rep_ov = payload.get("reported") or {}
        default_xbrl_surp = float(
            (0.0 if pd.isna(r["post_xbrl_eps"]) else r["post_xbrl_eps"])
            - (0.0 if pd.isna(r["pit_eps_expected_srw"]) else r["pit_eps_expected_srw"])
        )
        imm_ret_v = float(rep_ov.get("imm_return", 0.0 if pd.isna(r["imm_return"]) else r["imm_return"]))
        imm_abs_v = float(
            rep_ov.get(
                "imm_abs_return",
                abs(imm_ret_v) if "imm_return" in rep_ov else (0.0 if pd.isna(r["imm_abs_return"]) else r["imm_abs_return"]),
            )
        )
        xbrl_surp_v = float(rep_ov.get("post_xbrl_surprise", default_xbrl_surp))
        rep_scaled = _apply_impute_scale(
            np.array([imm_ret_v, imm_abs_v, xbrl_surp_v], dtype=np.float32),
            self.rep_med,
            self.rep_mean,
            self.rep_std,
        )

        cf_r = self.cf_by_event.get(event_idx)
        base_headline = (
            str(cf_r["original_headline"])
            if cf_r is not None
            else (str(r["rep_headline"]) if pd.notna(r.get("rep_headline")) else "")
        )
        custom_headline = payload.get("headline")
        force_no_news = bool(payload.get("force_no_news", False))

        if force_no_news or (custom_headline is not None and custom_headline.strip() == ""):
            emb_raw = np.zeros((768,), dtype=np.float32)
            sent_raw = np.zeros((3,), dtype=np.float32)
            has_n = 0.0
            enc_source = "Zero-Masked (No News)"
        elif custom_headline is not None and custom_headline.strip() != base_headline.strip():
            emb_raw, sent_raw = self.encode_headline(custom_headline)
            has_n = 1.0
            enc_source = "Live ProsusAI/finbert Encoding"
        else:
            emb_raw = self.npz["X_txt_emb"][event_idx].astype(np.float32)
            sent_raw = self.npz["X_txt_sent"][event_idx].astype(np.float32)
            has_n = float(self.npz["has_news"][event_idx])
            enc_source = "Cached Event FinBERT Embedding"

        emb_scaled = ((emb_raw[None, :] - self.txt_mean) / self.txt_std).astype(np.float32)
        x_txt_emb = torch.tensor(emb_scaled, dtype=torch.float32)
        x_txt_meta = torch.tensor(np.hstack([sent_raw, [has_n]]).astype(np.float32)[None, :], dtype=torch.float32)

        seq_pre = ((self.npz["X_mkt_seq"][event_idx : event_idx + 1] - self.seq_pre_mean) / self.seq_pre_std).astype(np.float32)
        seq_post = ((self.npz["X_mkt_seq_post"][event_idx : event_idx + 1] - self.seq_post_mean) / self.seq_post_std).astype(np.float32)
        is_post_sess = float(payload.get("is_post_session", int(r["is_post_session"])))

        predictions = []
        with torch.no_grad():
            for t_name, t_col, is_post_mode, label in TARGETS:
                if is_post_mode:
                    x_seq = torch.tensor(seq_post, dtype=torch.float32)
                    x_rep = torch.tensor(rep_scaled[None, :], dtype=torch.float32)
                    rep_avail = torch.ones((1, 1), dtype=torch.float32)
                    x_ctx = torch.tensor(np.hstack([ctx_scaled, [is_post_sess]]).astype(np.float32)[None, :], dtype=torch.float32)
                else:
                    x_seq = torch.tensor(seq_pre, dtype=torch.float32)
                    x_rep = torch.zeros((1, 3), dtype=torch.float32)
                    rep_avail = torch.zeros((1, 1), dtype=torch.float32)
                    x_ctx = torch.tensor(np.hstack([ctx_scaled, [0.0]]).astype(np.float32)[None, :], dtype=torch.float32)

                variants_out = {}
                for m_name in MODEL_VARIANTS:
                    mod = self.models.get((t_name, m_name))
                    if mod is None:
                        continue
                    logit, gates = mod(x_txt_emb, x_txt_meta, x_seq, x_mkt_tab, x_exp, x_rep, rep_avail, x_ctx, return_details=True)
                    prob = float(torch.sigmoid(logit[0]).item())
                    margin = abs(prob - 0.5)
                    t25 = self.thresholds.get((t_name, m_name, 0.25), 0.15)
                    t15 = self.thresholds.get((t_name, m_name, 0.15), 0.20)
                    tier = "Top 15% Selective" if margin >= t15 else ("Top 25% Selective" if margin >= t25 else "Full Coverage (Low Conf)")
                    g_vals = gates[0].cpu().numpy().tolist()
                    variants_out[m_name] = {
                        "probability": prob,
                        "predicted_class": int(prob >= 0.5),
                        "confidence_margin": margin,
                        "selective_tier": tier,
                        "val_threshold_25pct": t25,
                        "val_threshold_15pct": t15,
                        "gate_weights": {
                            "text_branch_a": float(g_vals[0]),
                            "market_branch_b": float(g_vals[1]),
                            "earn_branch_c": float(g_vals[2]),
                        },
                    }

                predictions.append({
                    "target": t_name,
                    "label": label,
                    "mode": "Post-Announcement (PEAD)" if is_post_mode else "Pre-Announcement",
                    "actual_label": int(r[t_col]),
                    "models": variants_out,
                })

        return {
            "event_idx": event_idx,
            "symbol": str(r["symbol"]),
            "filing_date": str(r["filing_date"]),
            "encoding_source": enc_source,
            "finbert_sentiment": {
                "positive": float(sent_raw[0]),
                "negative": float(sent_raw[1]),
                "neutral": float(sent_raw[2]),
                "has_news": int(has_n),
            },
            "predictions": predictions,
        }

    def run_counterfactual_compare(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        orig_h = str(payload.get("original_headline", "")).strip()
        para_h = str(payload.get("paraphrase_headline", "")).strip()
        ent_h = str(payload.get("entity_swap_headline", "")).strip()

        res_orig = self.predict({**payload, "headline": orig_h, "force_no_news": False})
        res_para = self.predict({**payload, "headline": para_h, "force_no_news": False})
        res_ent = self.predict({**payload, "headline": ent_h, "force_no_news": False})
        res_zero = self.predict({**payload, "headline": "", "force_no_news": True})

        rows = []
        for idx, t_meta in enumerate(TARGETS):
            for m_name in MODEL_VARIANTS:
                p0 = res_orig["predictions"][idx]["models"][m_name]["probability"]
                pp = res_para["predictions"][idx]["models"][m_name]["probability"]
                pe = res_ent["predictions"][idx]["models"][m_name]["probability"]
                pz = res_zero["predictions"][idx]["models"][m_name]["probability"]
                rows.append({
                    "Target": t_meta[3],
                    "Model Variant": "EARN-Fusion (+CF)" if "With_CF" in m_name else "EARN-Fusion (No CF)",
                    "P(Orig)": round(p0, 4),
                    "P(Para)": round(pp, 4),
                    "|Δp| Para": round(abs(p0 - pp), 4),
                    "P(Entity)": round(pe, 4),
                    "|Δp| Entity": round(abs(p0 - pe), 4),
                    "P(No-News)": round(pz, 4),
                })
        return rows
