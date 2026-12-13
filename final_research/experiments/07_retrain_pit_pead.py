"""Retrain ONLY PIT-affected PEAD_5d_Direction EARN models (5, 6, 8, 9) and Exhibit 99.1 PEAD (6, 8).

Preserves all original datasets, checkpoints, and CSVs in `final_research/{results,models,figures,tables}/`,
and preserves all pre-announcement horizons and unaffected PEAD baselines (1-4, 7) unchanged, saving all
corrected outputs separately inside `final_research/results_pit_pead/` and `final_research/models_pit_pead/`.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "final_research" / "src"
EXP_DIR = ROOT / "final_research" / "experiments"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_utils import train_only_impute_and_scale  # noqa: E402
from metrics import (  # noqa: E402
    bootstrap_auc_ci,
    compute_classification_metrics,
    paired_auc_bootstrap,
    selective_curve_validation_calibrated,
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    m03 = _load_module("m03_train", EXP_DIR / "03_train_and_evaluate_earn_fusion.py")
    m06 = _load_module("m06_ex991", EXP_DIR / "06_eval_ex991_pead.py")

    orig_res = ROOT / "final_research" / "results"
    pit_res = ROOT / "final_research" / "results_pit_pead"
    pit_mod = ROOT / "final_research" / "models_pit_pead"
    pit_mod.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pit_res / "earn_fusion_events_table.csv")
    df_orig = pd.read_csv(orig_res / "earn_fusion_events_table.csv")
    npz = np.load(pit_res / "earn_fusion_dataset.npz")

    # Verify PIT PEAD dataset integrity before training
    assert len(df) == 1773 and len(df_orig) == 1773
    masked_diff = (df_orig["post_xbrl_avail"] == 1.0) & (df["post_xbrl_avail"] == 0.0)
    assert int(df["post_xbrl_avail"].sum()) == 303, f"Expected 303 populated XBRL, got {int(df['post_xbrl_avail'].sum())}"
    assert int(masked_diff.sum()) == 93, f"Expected 93 masked rows, got {int(masked_diff.sum())}"
    assert df.loc[masked_diff, "split"].value_counts().to_dict() == {"train": 62, "validation": 17, "test": 14}
    assert df.loc[masked_diff, "post_xbrl_eps"].isna().all()
    print("[OK] Verified corrected PIT PEAD dataset: 1,773 events, 303 valid XBRL (<16:00 ET), 93 masked (62/17/14).")

    df["filing_date"] = pd.to_datetime(df["filing_date"])
    tr_all = (df["split"] == "train").to_numpy()
    va_all = (df["split"] == "validation").to_numpy()
    te_all = (df["split"] == "test").to_numpy()

    # Recompute strictly train-only preprocessing & scaling from corrected dataset (zero test leakage)
    X_mkt_tab, _, _, _ = train_only_impute_and_scale(df[m03.MKT_TAB_COLS].to_numpy(dtype=np.float32), tr_all)
    X_mkt_seq_post = m03.standardize_3d(npz["X_mkt_seq_post"], tr_all)

    X_txt_emb_raw = npz["X_txt_emb"]
    X_txt_sent_raw = npz["X_txt_sent"]
    has_news = npz["has_news"]
    X_txt_emb, t_mean, t_std = m03.standardize_2d_nonzero(X_txt_emb_raw, tr_all)
    X_txt_para = ((npz["X_txt_para"] - t_mean) / t_std).astype(np.float32)
    X_txt_ent = ((npz["X_txt_ent"] - t_mean) / t_std).astype(np.float32)
    X_txt_meta = np.hstack([X_txt_sent_raw, has_news[:, None]]).astype(np.float32)
    X_txt_meta_para = np.hstack([npz["X_sent_para"], has_news[:, None]]).astype(np.float32)
    X_txt_meta_ent = np.hstack([npz["X_sent_ent"], has_news[:, None]]).astype(np.float32)

    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(df))
    X_txt_shuf = X_txt_emb[perm_idx]
    X_meta_shuf = X_txt_meta[perm_idx]
    X_txt_zero = np.zeros_like(X_txt_emb)
    X_meta_zero = np.zeros_like(X_txt_meta)

    X_exp_scaled, _, _, _ = train_only_impute_and_scale(df[m03.EXP_COLS].to_numpy(dtype=np.float32), tr_all)
    X_exp = np.hstack([X_exp_scaled, np.zeros((len(df), 1), dtype=np.float32)]).astype(np.float32)

    rep_raw = np.column_stack([
        df["imm_return"].to_numpy(dtype=np.float32),
        df["imm_abs_return"].to_numpy(dtype=np.float32),
        df["post_xbrl_eps"].fillna(0.0).to_numpy(dtype=np.float32) - df["pit_eps_expected_srw"].fillna(0.0).to_numpy(dtype=np.float32),
    ])
    X_rep, _, _, _ = train_only_impute_and_scale(rep_raw, tr_all)
    ctx_base_scaled, _, _, _ = train_only_impute_and_scale(df[m03.CTX_COLS_BASE].to_numpy(dtype=np.float32), tr_all)
    sess_slot = df["is_post_session"].to_numpy(dtype=np.float32)[:, None]
    X_ctx = np.hstack([ctx_base_scaled, sess_slot]).astype(np.float32)
    rep_avail = np.ones((len(df), 1), dtype=np.float32)

    valid = df["pead_split_safe"].to_numpy(dtype=bool)
    tr_m, va_m, te_m = tr_all & valid, va_all & valid, te_all & valid
    y = df["pead_5d_direction"].to_numpy(dtype=np.int64)

    arrays = {
        "X_txt_emb": X_txt_emb, "X_txt_meta": X_txt_meta,
        "X_mkt_seq": X_mkt_seq_post, "X_mkt_tab": X_mkt_tab,
        "X_exp": X_exp, "X_rep": X_rep, "rep_avail": rep_avail, "X_ctx": X_ctx,
        "X_txt_para": X_txt_para, "X_txt_meta_para": X_txt_meta_para, "has_news": has_news,
    }

    orig_sum = pd.read_csv(orig_res / "earn_fusion_summary_comparison.csv", dtype={"p_vs_0_5": str})
    orig_seed = pd.read_csv(orig_res / "earn_fusion_per_seed_results.csv")
    orig_paired = pd.read_csv(orig_res / "earn_fusion_paired_tests.csv", dtype={"p_str": str})
    orig_cf = pd.read_csv(orig_res / "earn_fusion_counterfactual_consistency.csv")
    orig_sel = pd.read_csv(orig_res / "earn_fusion_selective_curves.csv")
    orig_gate = pd.read_csv(orig_res / "earn_fusion_gate_weights.csv")

    t_name = "PEAD_5d_Direction"
    affected_models = {
        "5_EARN_Only",
        "6_FinBERT_LSTM_EARN_Concat",
        "8_Full_No_CF_Consistency",
        "9_Full_With_CF_Consistency",
    }

    # Verify unaffected baseline 1
    p_va_cl, p_te_cl, _ = m03.fit_market_classical_baseline(X_mkt_tab, y, tr_m, va_m, te_m)
    m_cl = compute_classification_metrics(y[te_m], p_te_cl)
    orig_cl_auc = float(orig_sum.loc[(orig_sum["target"] == t_name) & (orig_sum["model"] == "1_Market_Only_Classical"), "auc_mean"].iloc[0])
    assert abs(m_cl["roc_auc"] - orig_cl_auc) < 1e-9, f"Baseline 1 mismatch: {m_cl['roc_auc']} vs {orig_cl_auc}"

    probs_by_model_te: dict[str, np.ndarray] = {"1_Market_Only_Classical": p_te_cl}
    probs_by_model_va: dict[str, np.ndarray] = {"1_Market_Only_Classical": p_va_cl}

    new_seed_rows = []
    new_sum_rows = []
    new_cf_rows = []
    new_sel_rows = []
    new_gate_rows = []

    cov_te_mask = te_m & (has_news > 0.5)
    n_boot = int(m03.CFG["training"]["bootstrap_draws"])

    for m_name, m_cfg, cf_lam, ab_exp in m03.MODEL_SPECS:
        is_affected = m_name in affected_models
        seed_metrics = []
        va_preds_seeds, te_preds_seeds = [], []
        para_deltas, para_logit_deltas, para_flips = [], [], []
        ent_deltas, ent_logit_deltas, ent_flips = [], [], []
        shuf_deltas, shuf_flips = [], []
        zero_deltas, zero_flips = [], []
        gates_list = []

        for seed in m03.SEEDS:
            _, p_va, p_te, model, g_info = m03.train_one_model(
                m_name, m_cfg, arrays, y, tr_m, va_m, te_m,
                seed=seed, cf_lambda=cf_lam, ablate_expectation=ab_exp,
            )
            met = compute_classification_metrics(y[te_m], p_te)
            seed_metrics.append(met)
            va_preds_seeds.append(p_va)
            te_preds_seeds.append(p_te)
            if "gate_0" in g_info:
                gates_list.append(g_info)

            if is_affected:
                new_seed_rows.append({
                    "target": t_name, "mode": "post_announcement",
                    "model": m_name, "seed": seed, "best_val_auc": g_info["best_val_auc"], **met,
                })
                if seed == 42:
                    ckpt = pit_mod / f"{t_name}_{m_name}_seed42.pt"
                    torch.save({"state_dict": model.state_dict(), "model_cfg": m_cfg, "target": t_name, "best_val_auc": g_info["best_val_auc"]}, ckpt)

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
                                torch.tensor(X_mkt_seq_post[cov_te_mask], dtype=torch.float32),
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
                    _, ps = _pred_cf(X_txt_shuf, X_meta_shuf)
                    _, pz = _pred_cf(X_txt_zero, X_meta_zero)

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

        ens_va = np.mean(va_preds_seeds, axis=0)
        ens_te = np.mean(te_preds_seeds, axis=0)
        probs_by_model_va[m_name] = ens_va
        probs_by_model_te[m_name] = ens_te

        sdf = pd.DataFrame(seed_metrics)
        if not is_affected:
            # Verify bit-for-bit equality against preserved baseline results for 2, 3, 4, 7
            orig_row = orig_sum[(orig_sum["target"] == t_name) & (orig_sum["model"] == m_name)].iloc[0]
            assert abs(float(sdf["roc_auc"].mean()) - float(orig_row["auc_mean"])) < 1e-9, f"{m_name} changed unexpectedly"
            assert abs(float(sdf["accuracy"].mean()) - float(orig_row["acc_mean"])) < 1e-9, f"{m_name} acc changed unexpectedly"
            print(f"[OK] Verified unaffected PEAD baseline {m_name} reproduces preserved AUC={orig_row['auc_mean']:.6f} identically.")
            continue

        ens_met = compute_classification_metrics(y[te_m], ens_te)
        b_ens = bootstrap_auc_ci(y[te_m], ens_te, n_boot=n_boot, seed=42)
        new_sum_rows.append({
            "target": t_name, "mode": "post_announcement",
            "model": m_name, "variant": f"5-seed (d={m_cfg.get('d_model', 64)}, cf={cf_lam})", "seeds": len(m03.SEEDS),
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
            new_gate_rows.append({
                "target": t_name, "model": m_name,
                **{c: float(gdf[c].mean()) for c in gdf.columns if c.startswith("gate_")},
            })
        if para_deltas:
            new_cf_rows.append({
                "target": t_name, "model": m_name, "n_covered_test": int(cov_te_mask.sum()),
                "para_mean_abs_dp": float(np.mean(para_deltas)), "para_mean_abs_dlogit": float(np.mean(para_logit_deltas)), "para_flip_rate": float(np.mean(para_flips)),
                "entity_mean_abs_dp": float(np.mean(ent_deltas)), "entity_mean_abs_dlogit": float(np.mean(ent_logit_deltas)), "entity_flip_rate": float(np.mean(ent_flips)),
                "shuffled_mean_abs_dp": float(np.mean(shuf_deltas)), "shuffled_flip_rate": float(np.mean(shuf_flips)),
                "no_news_mean_abs_dp": float(np.mean(zero_deltas)), "no_news_flip_rate": float(np.mean(zero_flips)),
            })
        if m_name in {"8_Full_No_CF_Consistency", "9_Full_With_CF_Consistency"}:
            for row in selective_curve_validation_calibrated(y[te_m], ens_te, ens_va):
                new_sel_rows.append({"target": t_name, "model": m_name, **row})

    new_paired_rows = []
    for lhs, rhs in [
        ("9_Full_With_CF_Consistency", "4_FinBERT_Plus_LSTM"),
        ("8_Full_No_CF_Consistency", "4_FinBERT_Plus_LSTM"),
        ("9_Full_With_CF_Consistency", "3_Market_LSTM"),
        ("9_Full_With_CF_Consistency", "7_Full_No_Expectation"),
        ("9_Full_With_CF_Consistency", "1_Market_Only_Classical"),
    ]:
        pa = paired_auc_bootstrap(y[te_m], probs_by_model_te[lhs], probs_by_model_te[rhs], n_boot=n_boot, seed=42)
        new_paired_rows.append({"target": t_name, "model_a": lhs, "model_b": rhs, "n_test": int(te_m.sum()), **pa})

    # Merge affected PEAD rows into exact preserved schema/order
    def _replace_rows(orig_df: pd.DataFrame, repl_rows: list[dict], key_cols: list[str]) -> pd.DataFrame:
        out = orig_df.copy()
        repl_df = pd.DataFrame(repl_rows)
        for col in repl_df.columns:
            if pd.api.types.is_string_dtype(repl_df[col].dtype) or repl_df[col].dtype == object:
                out[col] = out[col].astype(object)
        for _, rr in repl_df.iterrows():
            m = np.ones(len(out), dtype=bool)
            for k in key_cols:
                m &= (out[k].astype(str) == str(rr[k]))
            assert int(m.sum()) == 1, f"Expected 1 match for {key_cols}={[rr[k] for k in key_cols]}, got {int(m.sum())}"
            for col in repl_df.columns:
                out.loc[m, col] = rr[col]
        return out

    pit_sum = _replace_rows(orig_sum, new_sum_rows, ["target", "model"])
    pit_seed = _replace_rows(orig_seed, new_seed_rows, ["target", "model", "seed"])
    pit_paired = _replace_rows(orig_paired, new_paired_rows, ["target", "model_a", "model_b"])
    pit_cf = _replace_rows(orig_cf, new_cf_rows, ["target", "model"])
    pit_sel = _replace_rows(orig_sel, new_sel_rows, ["target", "model", "requested_coverage"])
    pit_gate = _replace_rows(orig_gate, new_gate_rows, ["target", "model"])

    pit_sum.to_csv(pit_res / "earn_fusion_summary_comparison.csv", index=False)
    pit_seed.to_csv(pit_res / "earn_fusion_per_seed_results.csv", index=False)
    pit_paired.to_csv(pit_res / "earn_fusion_paired_tests.csv", index=False)
    pit_cf.to_csv(pit_res / "earn_fusion_counterfactual_consistency.csv", index=False)
    pit_sel.to_csv(pit_res / "earn_fusion_selective_curves.csv", index=False)
    pit_gate.to_csv(pit_res / "earn_fusion_gate_weights.csv", index=False)
    shutil.copy2(orig_res / "earn_fusion_bigmover_test_predictions.csv", pit_res / "earn_fusion_bigmover_test_predictions.csv")

    print("\n=== UPDATED PIT-CLEAN PEAD SUMMARY (Models 5, 6, 8, 9) ===")
    print(pit_sum[(pit_sum["target"] == t_name) & (pit_sum["model"].isin(affected_models))][["model", "acc_mean", "f1_mean", "auc_mean", "ens_auc", "mcc_mean", "brier_mean", "ece_mean", "p_vs_0_5"]].to_string(index=False))

    # --- Exhibit 99.1 PEAD Re-evaluation (Configs 6 and 8; verify 2 and 4 preserved) ---
    ex = pd.read_csv(orig_res / "sec_ex991_texts.csv")
    z_ex = np.load(orig_res / "sec_ex991_finbert_cache.npz")
    emb_raw = z_ex["X_ex991_emb"].astype(np.float32)
    sent_raw = z_ex["X_ex991_sent"].astype(np.float32)
    has_ex = (ex["text_len"].fillna(0).to_numpy() >= 40).astype(np.float32)
    ex_t_mean = emb_raw[tr_all].mean(axis=0, keepdims=True)
    ex_t_std = emb_raw[tr_all].std(axis=0, keepdims=True) + 1e-6
    ex_arrays = {
        "X_txt_emb": ((emb_raw - ex_t_mean) / ex_t_std).astype(np.float32),
        "X_txt_meta": np.hstack([sent_raw, has_ex[:, None]]).astype(np.float32),
        "X_mkt_seq": X_mkt_seq_post, "X_mkt_tab": X_mkt_tab,
        "X_exp": X_exp, "X_rep": X_rep, "rep_avail": rep_avail, "X_ctx": X_ctx,
    }
    orig_ex_sum = pd.read_csv(orig_res / "sec_ex991_pead_ablation.csv", dtype={"p_vs_0_5": str})
    orig_ex_seed = pd.read_csv(orig_res / "sec_ex991_pead_per_seed.csv")
    base_pead = pit_sum[pit_sum["target"] == t_name].set_index("model")
    y_te = y[te_m]

    ex_specs = [
        ("2_FinBERT_Only", dict(use_text=True, use_market=False, use_earn=False, fusion_mode="concat")),
        ("4_FinBERT_Plus_LSTM", dict(use_text=True, use_market=True, use_earn=False, fusion_mode="concat")),
        ("6_FinBERT_LSTM_EARN_Concat", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="concat")),
        ("8_Full_No_CF_Consistency", dict(use_text=True, use_market=True, use_earn=True, fusion_mode="gated")),
    ]
    new_ex_seed_rows, new_ex_sum_rows = [], []
    for m_name, m_cfg in ex_specs:
        is_ex_affected = m_name in {"6_FinBERT_LSTM_EARN_Concat", "8_Full_No_CF_Consistency"}
        te_preds, accs, aucs, eces = [], [], [], []
        tmp_seeds = []
        for seed in m06.SEEDS:
            _, p_te = m06._train_seed(m_cfg, ex_arrays, y, tr_m, va_m, te_m, seed)
            te_preds.append(p_te)
            met = compute_classification_metrics(y_te, p_te)
            tmp_seeds.append({"model": m_name, "seed": seed, **met})
            accs.append(met["accuracy"])
            aucs.append(met["roc_auc"])
            eces.append(met["ece"])
        if not is_ex_affected:
            orow = orig_ex_sum[orig_ex_sum["model"] == m_name].iloc[0]
            assert abs(float(np.mean(aucs)) - float(orow["ex991_auc_mean"])) < 1e-9, f"Ex991 {m_name} changed unexpectedly"
            print(f"[OK] Verified unaffected Ex99.1 baseline {m_name} reproduces AUC={orow['ex991_auc_mean']:.6f} identically.")
            continue
        new_ex_seed_rows.extend(tmp_seeds)
        ens = np.mean(te_preds, axis=0)
        m_ens = compute_classification_metrics(y_te, ens)
        b_res = bootstrap_auc_ci(y_te, ens, n_boot=n_boot, seed=int(m06.CFG["training"]["bootstrap_seed"]))
        b_acc = float(base_pead.loc[m_name, "acc_mean"])
        b_auc = float(base_pead.loc[m_name, "auc_mean"])
        b_ece = float(base_pead.loc[m_name, "ece_mean"])
        new_ex_sum_rows.append({
            "target": t_name, "model": m_name, "ex991_cov": float(has_ex[te_m].mean()),
            "base_acc_mean": b_acc, "ex991_acc_mean": float(np.mean(accs)),
            "base_auc_mean": b_auc, "ex991_auc_mean": float(np.mean(aucs)),
            "ex991_auc_std": float(np.std(aucs)), "ex991_ens_auc": float(m_ens["roc_auc"]),
            "auc_ci_low": float(b_res["ci_lo"]), "auc_ci_high": float(b_res["ci_hi"]), "p_vs_0_5": b_res["p_str"],
            "base_ece_mean": b_ece, "ex991_ece_mean": float(np.mean(eces)),
            "delta_auc": float(np.mean(aucs) - b_auc), "delta_acc": float(np.mean(accs) - b_acc),
        })

    pit_ex_sum = _replace_rows(orig_ex_sum, new_ex_sum_rows, ["model"])
    pit_ex_seed = _replace_rows(orig_ex_seed, new_ex_seed_rows, ["model", "seed"])
    pit_ex_sum.to_csv(pit_res / "sec_ex991_pead_ablation.csv", index=False)
    pit_ex_seed.to_csv(pit_res / "sec_ex991_pead_per_seed.csv", index=False)

    print("\n=== UPDATED PIT-CLEAN EXHIBIT 99.1 PEAD ABLATION ===")
    print(pit_ex_sum[["model", "base_acc_mean", "ex991_acc_mean", "base_auc_mean", "ex991_auc_mean", "ex991_ens_auc", "p_vs_0_5", "base_ece_mean", "ex991_ece_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
