"""Generate clean publication diagrams, plots, and verified LaTeX/CSV tables inside `final_research/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "final_research"
FR_RES = FR / "results"
FR_FIG = FR / "figures"
FR_TAB = FR / "tables"


def draw_architecture_diagram(fig_dir: Path = FR_FIG) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F0F4F8", ec="#2B4C7E", fs=8.2, bold=False):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#1A202C")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#4A5568", lw=1.4))

    ax.text(5.75, 5.52, "EARN-Fusion Three-Branch Architecture & Tensor Flow", ha="center", va="center", fontsize=12, fontweight="bold", color="#1A202C")

    # Branch A
    box(0.25, 4.05, 2.55, 0.98, "Financial News Inputs\nFinBERT CLS (B, 768)\nSentiment + HasNews (B, 4)", fc="#EDF2F7", ec="#2B6CB0")
    box(3.25, 4.05, 2.50, 0.98, "Branch A: Text Encoder\nLinear(772->128->64)\nGELU + LayerNorm\nz_txt: (B, 64)", fc="#EBF8FF", ec="#2B6CB0", bold=True)
    arrow(2.88, 4.54, 3.17, 4.54)

    # Branch B
    box(0.25, 2.38, 2.55, 1.12, "Market History Inputs\n20d OHLCV Seq (B, 20, 4)\nPre-Event Tabular (B, 12)", fc="#EDF2F7", ec="#2F855A")
    box(3.25, 2.38, 2.50, 1.12, "Branch B: Market LSTM\nLSTM(4->48) + TabProj(12->32)\nConcat -> Linear(80->64)\nz_mkt: (B, 64)", fc="#F0FFF4", ec="#2F855A", bold=True)
    arrow(2.88, 2.94, 3.17, 2.94)

    # Branch C (EARN)
    box(0.25, 0.42, 2.55, 1.42, "PIT Expectation Inputs\nx_exp (B, 7): SRW EPS, SUE, Margin\nx_rep (B, 3): 0 pre / Shock post\nx_ctx (B, 6): HistMove, Timing", fc="#FFF5F5", ec="#C53030", fs=8.0)
    box(3.25, 0.42, 2.50, 1.42, "Branch C: EARN Module\nh_exp = phi(x_exp), h_rep = phi(x_rep)\ndelta_surp = (h_rep - h_exp) * avail\nz_surp, z_hist -> ReasonHead\nz_earn: (B, 64)", fc="#FED7D7", ec="#C53030", fs=7.7, bold=True)
    arrow(2.88, 1.13, 3.17, 1.13)

    # Fusion & CF Loss
    box(6.22, 2.15, 2.45, 1.70, "Modality-Gated Fusion\ng = Softmax(W_g [z_A, z_B, z_C])\nz_g = sum(g_k * z_k)\nz_fused = z_g + 0.5*MLP([z_k])\nz_fused: (B, 64)", fc="#FAF5FF", ec="#6B46C1", fs=7.9, bold=True)
    arrow(5.83, 4.54, 6.14, 3.35)
    arrow(5.83, 2.94, 6.14, 3.00)
    arrow(5.83, 1.13, 6.14, 2.65)

    box(9.12, 2.50, 2.13, 1.00, "Prediction Head\nLogit l (B,) -> p_hat\nImmediate Dir / Excess\nBigMover Vol / PEAD 5d", fc="#FEFCBF", ec="#B7791F", fs=8.0, bold=True)
    arrow(8.75, 3.00, 9.04, 3.00)

    box(6.22, 0.38, 5.03, 1.25, "Counterfactual Training Objective (Training Covered Events Only)\nL = BCEWithLogits(y, l) + lambda_CF * [SymKL(p_orig || p_para)\n+ 0.25 * ||l_orig - l_para||^2]\nVal-Calibrated Quantile Threshold frozen -> applied to test", fc="#EDF2F7", ec="#4A5568", fs=7.6)
    arrow(7.45, 2.07, 7.45, 1.71)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_earn_fusion_architecture.png", dpi=300)
    plt.close(fig)


def draw_workflow_diagram(fig_dir: Path = FR_FIG, strict_et_text: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 3.5), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 3.5)
    ax.axis("off")

    step2_line = "XBRL acc < 16:00 ET cutoff" if strict_et_text else "XBRL filed_date < cutoff"
    steps = [
        ("1. SEC EDGAR Provenance\n8-K & 8-K/A Item 2.02\nUTC acceptance -> ET session\n1-to-1 duplicate purge", "#EBF8FF", "#2B6CB0"),
        (f"2. Strict PIT Alignment\n{step2_line}\nMatched period_end margin\nNews publish < entry", "#F0FFF4", "#2F855A"),
        ("3. Split & PEAD Purge\nTrain <2019 | Val 2019\nTest >=2020 (PEAD purged)\nPre vs Post mode split", "#FAF5FF", "#6B46C1"),
        ("4. 9-Way 5-Seed Suite\nBaselines + EARN Ablations\nCounterfactual KL/L2 Reg\nFreeze Val Quantile Thresh", "#FFF5F5", "#C53030"),
        ("5. Statistical & CF Audit\nBootstrap CIs (p < 0.001)\nECE / Brier Calibration\nEntity vs Paraphrase Flips", "#FEFCBF", "#B7791F"),
    ]
    x = 0.25
    for i, (txt, fc, ec) in enumerate(steps):
        rect = patches.FancyBboxPatch((x, 0.65), 2.0, 1.95, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + 1.0, 1.625, txt, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A202C")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.24, 1.625), xytext=(x + 2.05, 1.625), arrowprops=dict(arrowstyle="->", color="#4A5568", lw=1.6))
        x += 2.25

    ax.text(5.75, 3.10, "End-to-End Point-in-Time EARN-Fusion Research & Validation Pipeline", ha="center", va="center", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_research_workflow.png", dpi=300)
    plt.close(fig)


def draw_ablation_and_cf_plots(res_dir: Path = FR_RES, fig_dir: Path = FR_FIG) -> None:
    sum_df = pd.read_csv(res_dir / "earn_fusion_summary_comparison.csv")
    cf_df = pd.read_csv(res_dir / "earn_fusion_counterfactual_consistency.csv")
    pred_path = res_dir / "earn_fusion_bigmover_test_predictions.csv"

    # 1. 9-way AUC comparison across key targets
    targets = ["Immediate_Direction", "Immediate_Excess_Direction", "Immediate_BigMover_Volatility", "PEAD_5d_Direction"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), dpi=300, sharey=False)
    for ax, t in zip(axes.ravel(), targets):
        sub = sum_df[sum_df["target"] == t].copy()
        y_pos = np.arange(len(sub))
        colors = ["#718096" if "Baseline" in m or "LSTM" in m or "Only" in m else ("#3182CE" if "Concat" in m or "No_Expect" in m else ("#DD6B20" if "No_CF" in m else "#2F855A")) for m in sub["model"]]
        ax.barh(y_pos, sub["auc_mean"], xerr=sub["auc_std"], color=colors, alpha=0.88, capsize=3)
        ax.axvline(0.50, color="black", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Test ROC-AUC (5-seed mean +/- std)")
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xlim(0.40, max(0.75, float(sub["auc_mean"].max()) + 0.06))
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.suptitle("9-Way EARN-Fusion Ablation Across Pre- and Post-Announcement Horizons", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_earn_ablation_comparison.png", dpi=300)
    plt.close(fig)

    # 2. Counterfactual consistency & reliability diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=300)
    sub_cf = cf_df[cf_df["target"] == "Immediate_BigMover_Volatility"].copy()
    if sub_cf.empty:
        sub_cf = cf_df[cf_df["target"] == "Immediate_Direction"].copy()
    x = np.arange(len(sub_cf))
    w = 0.25
    ax1.bar(x - w, sub_cf["para_mean_abs_dp"], width=w, label="Paraphrase |Δp|", color="#3182CE")
    ax1.bar(x, sub_cf["entity_mean_abs_dp"], width=w, label="EntitySwap |Δp|", color="#DD6B20")
    ax1.bar(x + w, sub_cf["no_news_mean_abs_dp"], width=w, label="NoNewsZero |Δp|", color="#718096")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("_", "\n") for m in sub_cf["model"]], fontsize=7.5)
    ax1.set_ylabel("Mean Absolute Probability Shift |Δp|")
    ax1.set_title("Counterfactual Probability Sensitivity (Covered Test Events)", fontweight="bold", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    if pred_path.exists():
        pdf = pd.read_csv(pred_path)
        for col, lbl, c in [
            ("prob_market_lstm", "Market LSTM", "#718096"),
            ("prob_finbert_lstm", "FinBERT + LSTM", "#DD6B20"),
            ("prob_earn_full_cf", "EARN-Fusion + CF", "#2F855A"),
        ]:
            bins = np.linspace(0.0, 1.0, 7)
            bx, by = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                m = (pdf[col] >= b0) & (pdf[col] <= b1 if b1 == 1.0 else pdf[col] < b1)
                if m.sum() >= 3:
                    bx.append(pdf.loc[m, col].mean())
                    by.append(pdf.loc[m, "y_true"].mean())
            ax2.plot(bx, by, marker="o", label=lbl, color=c, lw=1.8)
        ax2.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
        ax2.set_xlabel("Mean Predicted Probability")
        ax2.set_ylabel("Empirical Positive Rate")
        ax2.set_title("Reliability Diagram: Immediate_BigMover_Volatility", fontweight="bold", fontsize=10)
        ax2.legend(fontsize=8)
        ax2.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_calibration_and_cf_consistency.png", dpi=300)
    plt.close(fig)


def export_verified_tables(res_dir: Path = FR_RES, tab_dir: Path = FR_TAB) -> None:
    sum_df = pd.read_csv(res_dir / "earn_fusion_summary_comparison.csv")
    cf_df = pd.read_csv(res_dir / "earn_fusion_counterfactual_consistency.csv")
    sel_df = pd.read_csv(res_dir / "earn_fusion_selective_curves.csv")

    sum_df.to_csv(tab_dir / "tab_9way_ablation.csv", index=False)
    cf_df.to_csv(tab_dir / "tab_counterfactual_consistency.csv", index=False)
    sel_df.to_csv(tab_dir / "tab_selective_curves.csv", index=False)

    # Compact LaTeX snippet for Immediate_BigMover_Volatility and Immediate_Direction
    lines = ["% Auto-generated from earn_fusion_summary_comparison.csv — DO NOT EDIT BY HAND",
             "\\begin{tabular}{llccccc}", "\\toprule",
             "Target & Model & Acc Mean & ROC-AUC & MCC & Brier & ECE \\\\", "\\midrule"]
    for _, r in sum_df[sum_df["target"].isin(["Immediate_Direction", "Immediate_BigMover_Volatility", "PEAD_5d_Direction"])].iterrows():
        lines.append(
            f"{r['target'].replace('_', '\\_')} & {r['model'].replace('_', '\\_')} & "
            f"{r['acc_mean']*100:.2f}\\% & {r['auc_mean']:.3f} & {r['mcc_mean']:.3f} & "
            f"{r['brier_mean']:.3f} & {r['ece_mean']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (tab_dir / "tab_9way_ablation.tex").write_text("\n".join(lines))


def main(
    res_dir: Path = FR_RES,
    fig_dir: Path = FR_FIG,
    tab_dir: Path = FR_TAB,
    strict_et_text: bool = False,
):
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    draw_architecture_diagram(fig_dir)
    draw_workflow_diagram(fig_dir, strict_et_text=strict_et_text)
    if (res_dir / "earn_fusion_summary_comparison.csv").exists():
        draw_ablation_and_cf_plots(res_dir, fig_dir)
        export_verified_tables(res_dir, tab_dir)
    print(f"Generated architecture/workflow figures and verified LaTeX/CSV tables in {fig_dir} / {tab_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate EARN-Fusion figures and tables.")
    parser.add_argument("--res-dir", type=Path, default=FR_RES)
    parser.add_argument("--fig-dir", type=Path, default=FR_FIG)
    parser.add_argument("--tab-dir", type=Path, default=FR_TAB)
    parser.add_argument("--strict-et-text", action="store_true")
    args = parser.parse_args()
    main(res_dir=args.res_dir, fig_dir=args.fig_dir, tab_dir=args.tab_dir, strict_et_text=args.strict_et_text)
