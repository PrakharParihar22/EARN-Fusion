from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

AUDIT_ROOT = Path(__file__).resolve().parent.parent
EARN_ROOT = AUDIT_ROOT.parent / "EARN_FinData_Starter"
FIG_DIR = AUDIT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_rolling_auc_forest():
    audit_roll = pd.read_csv(AUDIT_ROOT / "results/rolling_bootstrap_significance.csv")
    mb_roll = pd.read_csv(AUDIT_ROOT / "results/multibackbone_rolling_backtest.csv")
    earn_roll = pd.read_csv(EARN_ROOT / "outputs/step25/rolling_cv_bootstrap_results.csv")

    rows = []
    for _, r in audit_roll.iterrows():
        rows.append({
            "label": f"[News Audit] {r['model']}",
            "mean": r["original_auc"],
            "lo": r["ci_95_lower"],
            "hi": r["ci_95_upper"],
            "group": "NewsAudit",
        })
    for _, r in mb_roll.iterrows():
        rows.append({
            "label": f"[News Multi-Backbone] {r['backbone']}",
            "mean": r["roc_auc"],
            "lo": r["ci_95_lower"],
            "hi": r["ci_95_upper"],
            "group": "Backbone",
        })
    seen_mkt = False
    for _, r in earn_roll.iterrows():
        if r["model"] == "Market":
            if seen_mkt:
                continue
            seen_mkt = True
            lbl = "[EARN] Market"
        else:
            lbl = f"[EARN] {r['model']} ({r['news_filter']})"
        rows.append({
            "label": lbl,
            "mean": r["roc_auc"],
            "lo": r["ci_95_lower"],
            "hi": r["ci_95_upper"],
            "group": "EARN",
        })

    df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)
    colors = {"NewsAudit": "#1f77b4", "Backbone": "#2ca02c", "EARN": "#d62728"}

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axvline(0.50, color="black", linestyle="--", linewidth=1.1, label="Random Baseline (0.50)")
    for i, r in df.iterrows():
        c = colors[r["group"]]
        ax.errorbar(
            r["mean"], i,
            xerr=[[max(0.0, r["mean"] - r["lo"])], [max(0.0, r["hi"] - r["mean"])]],
            fmt="o", color=c, ecolor=c, elinewidth=1.8, capsize=3.5, markersize=6,
        )
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Out-of-Fold ROC-AUC (95% Bootstrap CI)")
    ax.set_title("Rolling Temporal Cross-Validation Performance Across Both Research Tracks")
    ax.set_xlim(0.38, 0.64)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_rolling_backtest_auc_forest.png", dpi=300)
    plt.close(fig)


def fig2_structural_and_relevance():
    struct = pd.read_csv(AUDIT_ROOT / "semantic_audit/structural_sensitivity_summary.csv")
    news_all = pd.read_csv(EARN_ROOT / "outputs/step22/all_news_classified_2017_2020.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel A: Structural controls flip rates
    conds = ["Shuffled", "OtherStock_SameDate", "TemporalShift", "NoNews_TrainingMean"]
    x = np.arange(len(conds))
    w = 0.35
    txt_flips = [struct[(struct["condition"] == c) & (struct["model"] == "Text")]["flip_rate"].values[0] * 100 for c in conds]
    fus_flips = [struct[(struct["condition"] == c) & (struct["model"] == "EqualLateFusion")]["flip_rate"].values[0] * 100 for c in conds]

    axes[0].bar(x - w / 2, txt_flips, width=w, label="Text Only", color="#d62728", alpha=0.88)
    axes[0].bar(x + w / 2, fus_flips, width=w, label="Equal Late Fusion", color="#1f77b4", alpha=0.88)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Shuffled", "Other Stock", "Temporal Shift", "No News Mean"], rotation=15)
    axes[0].set_ylabel("Prediction Flip Rate (%)")
    axes[0].set_title("(a) Structural Ablation Flip Rates (n = 2,287)")
    axes[0].set_ylim(0, 62)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: EARN news relevance breakdown
    cats = ["DIRECT", "INDIRECT", "IRRELEVANT", "UNCERTAIN"]
    counts = [int((news_all["predicted_label"] == c).sum()) for c in cats]
    pcts = [100.0 * c / sum(counts) for c in counts]
    bar_colors = ["#2ca02c", "#ff7f0e", "#7f7f7f", "#9467bd"]
    bars = axes[1].bar(cats, pcts, color=bar_colors, alpha=0.88)
    for bar, cnt, pct in zip(bars, counts, pcts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, pct + 1.0, f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylabel("Share of Matched Articles (%)")
    axes[1].set_title(f"(b) EARN Historical News Relevance Audit (n = {sum(counts):,})")
    axes[1].set_ylim(0, max(pcts) + 10)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_structural_vs_relevance_audit.png", dpi=300)
    plt.close(fig)


def fig3_counterfactual_and_calipers():
    mb_cf = pd.read_csv(AUDIT_ROOT / "semantic_audit/multibackbone_counterfactual_robustness.csv")
    cal = pd.read_csv(AUDIT_ROOT / "semantic_audit/distance_matched_semantic_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel A: Multi-backbone EntitySwap vs Paraphrase
    x = np.arange(len(mb_cf))
    w = 0.35
    axes[0].bar(x - w / 2, mb_cf["entity_mean_abs_delta"], width=w, label="EntitySwap (Should Change)", color="#1f77b4")
    axes[0].bar(x + w / 2, mb_cf["paraphrase_mean_abs_delta"], width=w, label="Paraphrase (Should Be Invariant)", color="#d62728")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([b.upper() for b in mb_cf["backbone"]])
    axes[0].set_ylabel("Mean |Δ P(Up)|")
    axes[0].set_title("(a) Multi-Backbone Counterfactual Shift (n = 78 pairs)")
    axes[0].set_ylim(0, max(mb_cf["entity_mean_abs_delta"].max(), mb_cf["paraphrase_mean_abs_delta"].max()) * 1.25)
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Distance-matched FinBERT caliper comparison
    xc = np.arange(len(cal))
    axes[1].bar(xc - w / 2, cal["mean_entity_abs_delta"], width=w, label="EntitySwap", color="#1f77b4")
    axes[1].bar(xc + w / 2, cal["mean_paraphrase_abs_delta"], width=w, label="Paraphrase", color="#d62728")
    for idx, r in cal.iterrows():
        top = max(r["mean_entity_abs_delta"], r["mean_paraphrase_abs_delta"])
        axes[1].text(idx, top + 0.0025, f"p={r['bootstrap_p']:.3f}\n(n={int(r['n'])})", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([f"Caliper ≤ {r['caliper']}" for _, r in cal.iterrows()])
    axes[1].set_ylabel("Mean |Δ P(Up)|")
    axes[1].set_title("(b) Distance-Matched Counterfactual Test (FinBERT)")
    axes[1].set_ylim(0, max(cal["mean_paraphrase_abs_delta"]) + 0.018)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_entity_vs_paraphrase_multibackbone.png", dpi=300)
    plt.close(fig)


def fig4_multiseed_deep_and_earn_cf():
    earn_seeds = pd.read_csv(EARN_ROOT / "outputs/step25/multiseed_deep_fusion_results.csv")
    audit_seeds = pd.read_csv(AUDIT_ROOT / "results/deep_fusion_multiseed_balanced.csv")
    earn_cf = pd.read_csv(EARN_ROOT / "outputs/step25/earn_news_counterfactual_controls.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # Panel A: Multi-seed ROC-AUC across deep models
    groups = []
    short_map = {
        ("DeepFusion_LSTM_FinBERT", "all_30d"): "EARN Fusion\n(All-30d)",
        ("DeepFusion_LSTM_FinBERT", "direct_30d"): "EARN Fusion\n(Direct-30d)",
        ("DeepFusion_LSTM_FinBERT", "relevant_30d"): "EARN Fusion\n(Rel-30d)",
        ("Market_LSTM", "none"): "EARN LSTM\n(Market)",
    }
    for (m, nf), grp in earn_seeds.groupby(["model", "news_filter"]):
        lbl = short_map.get((m, nf), f"{m}\n({nf})")
        groups.append((lbl, grp["roc_auc"].mean(), grp["roc_auc"].std()))
    groups.append(("Audit Fusion\n(Bal. BCE)", audit_seeds["test_roc_auc"].mean(), audit_seeds["test_roc_auc"].std()))

    labels, means, stds = zip(*groups)
    xg = np.arange(len(labels))
    axes[0].axhline(0.50, color="black", linestyle="--", linewidth=1.0)
    axes[0].bar(xg, means, yerr=stds, capsize=4, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#7f7f7f", "#9467bd"], alpha=0.88)
    axes[0].set_xticks(xg)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Test ROC-AUC (Mean ± SD, 5 Seeds)")
    axes[0].set_title("(a) Multi-Seed Deep Sequence & Fusion Stability")
    axes[0].set_ylim(0.42, 0.57)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: EARN counterfactual news shifts
    xc = np.arange(len(earn_cf))
    ax2 = axes[1].twinx()
    b1 = axes[1].bar(xc - 0.18, earn_cf["mean_abs_delta"], width=0.36, color="#1f77b4", label="Mean |Δ P(Up)|")
    b2 = ax2.bar(xc + 0.18, earn_cf["flip_rate"] * 100, width=0.36, color="#d62728", alpha=0.85, label="Flip Rate (%)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(["NoNews (Zero)", "Shuffled Event", "Unfiltered All-30d"], rotation=10)
    axes[1].set_ylabel("Mean |Δ P(Up)|", color="#1f77b4")
    ax2.set_ylabel("Flip Rate (%)", color="#d62728")
    axes[1].set_ylim(0, 0.19)
    ax2.set_ylim(0, 110)
    axes[1].set_title("(b) EARN Covered-Test Counterfactual Controls (n = 30)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_multiseed_and_earn_counterfactuals.png", dpi=300)
    plt.close(fig)


def fig5_sec_edgar_provenance():
    gaap_sum = pd.read_csv(EARN_ROOT / "outputs/step27/sec_gaap_divergence_summary.csv")
    sec_bench = pd.read_csv(EARN_ROOT / "outputs/step27/sec_verified_benchmark_results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel A: Kaggle vs SEC release_time coverage & rescue
    cats = ["Agree\n(Known)", "Disagree\n(Known)", "Rescued\nby SEC", "No 8-K /\nUnknown"]
    vals = [1465, 8, 313, 245]
    cols = ["#2ca02c", "#d62728", "#1f77b4", "#7f7f7f"]
    b0 = axes[0].bar(range(len(cats)), vals, color=cols, alpha=0.88)
    for bar, v in zip(b0, vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 25, f"{v}\n({100*v/2031:.1f}%)", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(range(len(cats)))
    axes[0].set_xticklabels(cats, fontsize=8)
    axes[0].set_ylabel("Earnings Events (n = 2,031)")
    axes[0].set_title("(a) SEC 8-K Release-Time Audit")
    axes[0].set_ylim(0, 1750)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: SEC GAAP vs Kaggle EPS reconciliation
    g_labels = ["Exact Match\n(<= $0.02)", "Split-Ratio\nRestatement", "Non-GAAP / Basis\nDivergence"]
    g_cols = ["#2ca02c", "#ff7f0e", "#d62728"]
    b1 = axes[1].bar(range(len(gaap_sum)), gaap_sum["pct"], color=g_cols, alpha=0.88)
    for bar, (_, r) in zip(b1, gaap_sum.iterrows()):
        axes[1].text(bar.get_x() + bar.get_width() / 2, r["pct"] + 1.5, f"{int(r['count'])}\n({r['pct']:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(range(len(g_labels)))
    axes[1].set_xticklabels(g_labels, fontsize=8.5)
    axes[1].set_ylabel("Share of Paired Filings (%)")
    axes[1].set_title("(b) SEC GAAP Diluted vs Kaggle EPS (n = 1,201)")
    axes[1].set_ylim(0, 76)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: SEC-Timed Immediate Reaction vs Drift ROC-AUC
    imm = sec_bench[sec_bench["target"] == "SEC_Immediate_Reaction"].reset_index(drop=True)
    drf = sec_bench[sec_bench["target"] == "SEC_Verified_Drift_t1_t2"].reset_index(drop=True)
    m_labels = ["Market", "Text\n(All-30d)", "Fusion\n(All-30d)", "Text\n(Direct-30d)", "Fusion\n(Direct-30d)"]
    xm = np.arange(len(m_labels))
    w = 0.35
    axes[2].axhline(0.50, color="black", linestyle="--", linewidth=1.0)
    axes[2].bar(xm - w / 2, imm["roc_auc"], width=w, label="Immediate Reaction (n=235)", color="#1f77b4", alpha=0.88)
    axes[2].bar(xm + w / 2, drf["roc_auc"], width=w, label="Drift t+1->t+2 (n=237)", color="#ff7f0e", alpha=0.88)
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(m_labels, fontsize=8)
    axes[2].set_ylabel("Test ROC-AUC")
    axes[2].set_title("(c) SEC-Verified Reaction vs Drift")
    axes[2].set_ylim(0.42, 0.62)
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_sec_edgar_provenance_audit.png", dpi=300)
    plt.close(fig)


def main():
    fig1_rolling_auc_forest()
    fig2_structural_and_relevance()
    fig3_counterfactual_and_calipers()
    fig4_multiseed_deep_and_earn_cf()
    fig5_sec_edgar_provenance()
    print("Generated 5 publication figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
