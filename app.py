from pathlib import Path
import sys
import pandas as pd
import streamlit as st

from EARN_FinData_Starter.step20_news_relevance_filter import ALIASES_LOWER, classify

ROOT = Path(__file__).resolve().parent
FR_DIR = ROOT / "final_research"
FR_FIG = FR_DIR / "figures"

st.set_page_config(
    page_title="EARN-Fusion | Easy Research Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e40af 100%);
    color: #f8fafc;
    padding: 1.4rem 1.75rem;
    border-radius: 14px;
    margin-bottom: 1.15rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.10);
}
.hero-box h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #ffffff;
}
.hero-box p {
    margin: 0;
    font-size: 0.98rem;
    color: #dbeafe;
    line-height: 1.5;
}
.step-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #1d4ed8;
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    height: 100%;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.step-card.amber { border-top-color: #d97706; }
.step-card.green { border-top-color: #059669; }
.step-card h4 {
    margin: 0 0 0.45rem 0;
    font-size: 1.03rem;
    color: #0f172a;
}
.step-card p {
    margin: 0;
    font-size: 0.92rem;
    color: #334155;
    line-height: 1.52;
}
.verdict-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
}
.small-note {
    font-size: 0.84rem;
    color: #475569;
    margin-top: 0.35rem;
}
</style>
"""


@st.cache_data
def load_csv(rel_path: str) -> pd.DataFrame:
    path = ROOT / rel_path
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_resource
def get_live_engine():
    try:
        src_dir = FR_DIR / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from live_inference import EARNFusionEngine  # noqa: E402

        return EARNFusionEngine(), None
    except Exception as exc:
        return None, str(exc)


def fmt_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def render_sidebar_guide() -> None:
    st.sidebar.markdown("## 🎤 30-Second Speech Guide")
    st.sidebar.markdown(
        """
Use these 3 points when explaining the project:

1. **The Problem:** Most stock-news AI looks good only because of hidden data leaks (`78%` irrelevant news, `65%` mismatched Kaggle EPS).
2. **Our Fix:** We audited `14,372` official SEC 8-K Item 2.02 filings (`364` firms) with zero look-ahead bias and combined **News + Prices + SEC Filings**.
3. **The Honest Result:** Up/Down direction is near a coin flip (`~55%`), **but Big Moves (`|return| > 2.66%`) are predictable** (`0.7055` AUC; **`80.26%`** top-confidence accuracy), and rewording headlines no longer flips predictions (`29.2×` stabler).
"""
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("EARN-Fusion · 42 Active Firms (Track 2) · 364 Firms (Scaled364) · 4,686 News Rows (Track 1)")


def render_simple_overview() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>EARN-Fusion: Predicting Stock Moves Around Earnings</h1>
            <p>An honest, leak-free AI that reads <b>Financial News</b>, <b>Price History</b>, and <b>Official SEC Filings</b> — built to separate what truly works from dataset illusions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1_lin = load_csv("Financial-News-Semantic-Audit/results/linear_multimodal_fusion.csv")
    fr_sum = load_csv("final_research/results/earn_fusion_summary_comparison.csv")
    fr_cf = load_csv("final_research/results/earn_fusion_counterfactual_consistency.csv")
    s30_clean = load_csv("EARN_FinData_Starter/outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv")

    if any(df.empty for df in (t1_lin, fr_sum, fr_cf, s30_clean)):
        st.error("Required summary CSV files are missing under `final_research/results/` or `outputs/step30/`.")
        return

    t1_lf = t1_lin[t1_lin["model"] == "Late_Fusion_Equal"].iloc[0]
    ef_dir = fr_sum[(fr_sum["target"] == "Immediate_Direction") & (fr_sum["model"] == "9_Full_With_CF_Consistency")].iloc[0]
    ef_bm_concat = fr_sum[(fr_sum["target"] == "Immediate_BigMover_Volatility") & (fr_sum["model"] == "6_FinBERT_LSTM_EARN_Concat")].iloc[0]
    ef_bm_gated = fr_sum[(fr_sum["target"] == "Immediate_BigMover_Volatility") & (fr_sum["model"] == "8_Full_No_CF_Consistency")].iloc[0]
    bm_sel = s30_clean[
        (s30_clean["target"] == "Immediate_BigMover_Volatility")
        & (s30_clean["regime"] == "TrainScaled400_EvalNews46")
        & (s30_clean["coverage"] == 0.25)
    ].iloc[0]
    cf_pead_nocf = fr_cf[(fr_cf["target"] == "PEAD_5d_Direction") & (fr_cf["model"] == "8_Full_No_CF_Consistency")].iloc[0]
    cf_pead_cf = fr_cf[(fr_cf["target"] == "PEAD_5d_Direction") & (fr_cf["model"] == "9_Full_With_CF_Consistency")].iloc[0]
    cf_ratio = cf_pead_nocf["para_mean_abs_dp"] / cf_pead_cf["para_mean_abs_dp"]

    st.subheader("1. The Project in 3 Simple Steps")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """<div class="step-card amber">
            <h4>① What Was Broken Before?</h4>
            <p>Public news and earnings datasets contain massive noise: only <b>21.98%</b> of scraped headlines actually talk about the company, and public Kaggle EPS fails to match official SEC GAAP EPS <b>65.45%</b> of the time.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """<div class="step-card">
            <h4>② How EARN-Fusion Fixes It</h4>
            <p>We verified <b>14,372 SEC 8-K filings (364 firms)</b> strictly before earnings release and combined 3 inputs: <b>News (FinBERT)</b>, <b>20-Day Prices (LSTM)</b>, and <b>SEC Filings (EARN)</b>, plus paraphrase consistency training.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="step-card green">
            <h4>③ What Actually Works?</h4>
            <p>Nobody reliably beats a coin flip on <b>Up vs. Down (~55%)</b>. Instead, spotting <b>Big Moves (&gt;2.66%)</b> reaches <b>{ef_bm_concat['auc_mean']:.4f} AUC</b> (concat; {ef_bm_gated['auc_mean']:.3f} gated) and <b>{fmt_pct(bm_sel['accuracy'])}</b> top-confidence accuracy across 364 firms, while cutting rewording drift <b>{cf_ratio:.1f}×</b>.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Official SEC Events", "14,372", "364 companies checked")
    k2.metric("Up vs. Down Guess", fmt_pct(ef_dir["acc_mean"]), "Near 50/50 (efficient market)")
    k3.metric("Big Move Score (AUC)", f"{ef_bm_concat['auc_mean']:.4f}", "Best 3-branch model (p < 0.001 vs chance)")
    k4.metric("Top-Confidence Big Move", fmt_pct(bm_sel["accuracy"]), f"When confident (32.8% of days)")

    st.subheader("2. Quick Cheat Sheet: Every Result in Plain English")
    quick_rows = [
        {
            "Question We Asked": "Can daily news predict tomorrow's stock direction?",
            "Dataset Used": "Track 1 Daily News (688 test days)",
            "Score": f"{fmt_pct(t1_lf['accuracy'])} Acc | {t1_lf['roc_auc']:.3f} AUC",
            "Simple Meaning": "Basically a coin flip once duplicate headlines are removed.",
        },
        {
            "Question We Asked": "Can AI predict if earnings push a stock Up or Down?",
            "Dataset Used": "Track 2 SEC Filings (231 test events)",
            "Score": f"{fmt_pct(ef_dir['acc_mean'])} Acc | {ef_dir['auc_mean']:.3f} AUC",
            "Simple Meaning": "Markets react too fast; public data alone cannot beat efficiency.",
        },
        {
            "Question We Asked": "Can AI warn BEFORE a Big Price Jump (|move| > 2.66%)?",
            "Dataset Used": "Track 2 SEC Filings (42 active firms)",
            "Score": f"{fmt_pct(ef_bm_concat['acc_mean'])} Acc | {ef_bm_concat['auc_mean']:.4f} AUC",
            "Simple Meaning": "Yes vs random chance (p < 0.001); 3-branch gated hits 0.0451 ECE calibration.",
        },
        {
            "Question We Asked": "Does Big Move prediction improve if the AI skips uncertain days?",
            "Dataset Used": "Scaled 364-Firm Test (News46 tier)",
            "Score": f"{fmt_pct(bm_sel['accuracy'])} Acc | {bm_sel['roc_auc']:.3f} AUC",
            "Simple Meaning": "Yes! On its highest-confidence ~33% picks, accuracy jumps to 80.26%.",
        },
        {
            "Question We Asked": "Does simply rewording a headline break the AI?",
            "Dataset Used": "73 News-Covered Earnings Events",
            "Score": f"{fmt_pct(cf_pead_cf['para_flip_rate'])} flip rate",
            "Simple Meaning": f"Rewording sensitivity drops {cf_ratio:.1f}× (note: entity/polarity shifts also soften).",
        },
    ]
    st.dataframe(pd.DataFrame(quick_rows), width="stretch", hide_index=True)

    st.subheader("3. How the AI Makes a Prediction (Visual Diagram)")
    arch_path = FR_FIG / "fig_earn_fusion_architecture.png"
    if arch_path.exists():
        st.image(str(arch_path), width="stretch")
        st.caption(
            "Simple summary: (Top) FinBERT reads news headlines, (Middle) LSTM reads the last 20 days of prices, "
            "(Bottom) EARN compares prior SEC filings against expectations, and the purple gate combines all three."
        )


def render_live_demo() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>Try EARN-Fusion Live on Real SEC Earnings Days</h1>
            <p>Pick a real earnings event, edit the news headline if you want, and click <b>Run Prediction</b>. Technical numbers stay hidden unless you open Advanced Options.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    engine, err = get_live_engine()
    if engine is None:
        st.warning(f"Live PyTorch/FinBERT runner is not available right now (`{err}`). Check Tab 1 and Tab 3 for full verified results.")
        return

    with st.container(border=True):
        c1, c2 = st.columns([2.4, 1.2])
        only_cov = c2.checkbox("Show only days with a real news headline", value=True)
        events = engine.list_events(split="test", only_covered=only_cov)
        if not events:
            st.info("No test events found with this filter.")
            return

        labels = []
        for ev in events:
            ret_str = f"Actual move: {ev['imm_return']*100:+.2f}%" if ev["imm_return"] is not None else "Actual move: N/A"
            news_tag = "Direct News" if ev["is_direct"] else ("Has News" if ev["has_news"] else "No News")
            labels.append(f"{ev['symbol']} · {ev['filing_date']} ({ev['session'].upper()}) — {news_tag} — {ret_str}")

        sel_idx = c1.selectbox("Step 1: Pick a Real Earnings Day (2020+ Test Set)", range(len(events)), format_func=lambda i: labels[i])

    chosen = events[sel_idx]
    feat = engine.get_event_features(chosen["event_idx"])

    with st.form("easy_live_form"):
        headline = st.text_area(
            "Step 2: Financial News Headline (Edit this sentence to see how FinBERT & EARN-Fusion react!)",
            value=feat["headline"] or "Company reports quarterly earnings inline with prior year margins.",
            height=75,
        )

        # Keep technical numbers inside an optional collapsed expander so beginners aren't overwhelmed
        with st.expander("⚙️ Optional: Advanced Market & SEC Filing Numbers (Pre-filled cleanly)"):
            force_no_news = st.checkbox("Pretend there is NO news coverage", value=not bool(feat["has_news"]))
            m_col, e_col, p_col = st.columns(3)
            with m_col:
                st.markdown("**Price History**")
                mom5 = st.number_input("5-Day Momentum", value=float(feat["market"]["momentum_5d"]), format="%.4f")
                vol20 = st.number_input("20-Day Volatility", value=float(feat["market"]["volatility_20d"]), format="%.4f")
                volr = st.number_input("Volume Ratio", value=float(feat["market"]["volume_ratio_20d"]), format="%.3f")
                ret1 = st.number_input("Prior-Day Return", value=float(feat["market"]["return_1d"]), format="%.4f")
            with e_col:
                st.markdown("**SEC Expectations**")
                eps_last = st.number_input("Prior GAAP EPS", value=float(feat["expectation"]["pit_eps_last"] or 0.0), format="%.3f")
                eps_srw = st.number_input("Seasonal Expected EPS", value=float(feat["expectation"]["pit_eps_expected_srw"] or 0.0), format="%.3f")
                eps_sue = st.number_input("Surprise Score (SUE)", value=float(feat["expectation"]["pit_eps_sue_4q"] or 0.0), format="%.3f")
                hist_mv = st.number_input("Past Avg Earnings Move", value=float(feat["context"]["hist_4q_abs_move"] or 0.0), format="%.4f")
            with p_col:
                st.markdown("**Post-Filing Only (5-Day Drift)**")
                imm_ret_in = st.number_input("Event-Day Return", value=float(feat["reported"]["imm_return"]), format="%.4f")
                post_surp_in = st.number_input("XBRL EPS Surprise", value=float(feat["reported"]["post_xbrl_surprise"]), format="%.3f")

        submitted = st.form_submit_button("🔮 Step 3: Run Prediction", type="primary", use_container_width=True)

    payload = {
        "event_idx": feat["event_idx"],
        "headline": headline,
        "force_no_news": force_no_news,
        "market": {"momentum_5d": mom5, "volatility_20d": vol20, "volume_ratio_20d": volr, "return_1d": ret1},
        "expectation": {"pit_eps_last": eps_last, "pit_eps_expected_srw": eps_srw, "pit_eps_sue_4q": eps_sue},
        "context": {"hist_4q_abs_move": hist_mv},
        "reported": {"imm_return": imm_ret_in, "post_xbrl_surprise": post_surp_in},
    }

    if submitted or "last_ev" not in st.session_state or st.session_state["last_ev"] != feat["event_idx"]:
        st.session_state["last_ev"] = feat["event_idx"]

    res = engine.predict(payload)
    fs = res["finbert_sentiment"]

    st.markdown("### Result Summary")
    st.info(
        f"**News Sentiment Read by FinBERT:** Positive **{fs['positive']*100:.0f}%** · "
        f"Negative **{fs['negative']*100:.0f}%** · Neutral **{fs['neutral']*100:.0f}%**  "
        f"|  Source: `{res['encoding_source']}`"
    )

    bm_pred = res["predictions"][0]
    dir_pred = res["predictions"][1]
    bm_cf = bm_pred["models"]["9_Full_With_CF_Consistency"]
    dir_cf = dir_pred["models"]["9_Full_With_CF_Consistency"]

    left_card, right_card = st.columns(2)
    with left_card:
        with st.container(border=True):
            st.markdown("#### 🎯 Big Move Alert (`|Move| > 2.66%`)")
            p_bm = bm_cf["probability"] * 100
            conf_clean = "High Confidence Alert" if "Selective" in bm_cf["selective_tier"] else "Low Confidence (Skip)"
            st.metric("Chance of a Big Jump/Drop", f"{p_bm:.1f}%", conf_clean)
            actual_bm = "Yes (Big Move)" if bm_pred["actual_label"] == 1 else "No (Normal Move)"
            match_bm = "Correct ✅" if bm_cf["predicted_class"] == bm_pred["actual_label"] else "Missed ❌"
            st.write(f"**What actually happened:** {actual_bm} ({match_bm})")

    with right_card:
        with st.container(border=True):
            st.markdown("#### 📈 Up or Down Guess (Direction)")
            p_dir = dir_cf["probability"] * 100
            st.metric("Chance Stock Goes UP", f"{p_dir:.1f}%", "Note: Market direction stays ~55%")
            actual_dir = "Went UP" if dir_pred["actual_label"] == 1 else "Went DOWN"
            match_dir = "Correct ✅" if dir_cf["predicted_class"] == dir_pred["actual_label"] else "Missed ❌"
            st.write(f"**What actually happened:** {actual_dir} ({match_dir})")

    gw = bm_cf["gate_weights"]
    st.markdown("#### 🧠 Which Input Did the AI Trust Most Here?")
    gate_df = pd.DataFrame(
        {
            "Input Branch": ["News Headline (FinBERT)", "20-Day Prices (LSTM)", "SEC Filings (EARN)"],
            "Share of Attention": [gw["text_branch_a"], gw["market_branch_b"], gw["earn_branch_c"]],
        }
    ).set_index("Input Branch")
    st.bar_chart(gate_df, height=150, horizontal=True)

    with st.expander("See Extra Model Outputs (Market-Adjusted Direction & 5-Day Drift)"):
        for extra in res["predictions"][2:]:
            ec = extra["models"]["9_Full_With_CF_Consistency"]
            st.write(f"- **{extra['label']}** (`{extra['mode']}`): **{ec['probability']*100:.1f}%** chance UP (Actual label: `{extra['actual_label']}`)")

    with st.expander("🔄 Rewording Test: What Happens If We Say the Same Headline Differently?"):
        st.write("Test whether rewording the headline flips the prediction vs. changing the company name:")
        with st.form("simple_cf_form"):
            c_a, c_b, c_c = st.columns(3)
            cf_orig = c_a.text_area("Original", value=feat["headline"] or "Apple reports strong quarterly earnings beat.", height=70)
            cf_para = c_b.text_area("Reworded (Same Meaning)", value=feat["paraphrase_headline"] or "Quarterly earnings at Apple beat expectations strongly.", height=70)
            cf_ent = c_c.text_area("Different Company", value=feat["entity_swap_headline"] or "Microsoft reports strong quarterly earnings beat.", height=70)
            run_cf = st.form_submit_button("Test Rewording Stability", use_container_width=True)
        if run_cf:
            cf_rows = engine.run_counterfactual_compare(
                {**payload, "original_headline": cf_orig, "paraphrase_headline": cf_para, "entity_swap_headline": cf_ent}
            )
            st.dataframe(pd.DataFrame(cf_rows), width="stretch", hide_index=True)

    with st.expander("🔍 Headline Noise Checker: Is Any Headline Actually About a Stock?"):
        st.write("Our audit found `78%` of scraped headlines mention a ticker without being direct news about the company. Test any headline here:")
        tickers = sorted(ALIASES_LOWER.keys())
        tcol1, tcol2 = st.columns([1, 3])
        sym = tcol1.selectbox("Company Ticker", tickers, index=tickers.index("NVDA") if "NVDA" in tickers else 0)
        chk_title = tcol2.text_input("Headline", value="Nvidia revenue surges as AI data center demand grows")
        chk_body = st.text_area("Short Summary / Lead", value="Nvidia reported quarterly results well above consensus estimates.", height=70)
        if st.button("Check Relevance"):
            label, reason, _, _ = classify({"symbol": sym, "title": chk_title, "maintext": chk_body})
            if label == "DIRECT":
                st.success(f"**DIRECT** — Truly about {sym} ({reason})")
            elif label == "INDIRECT":
                st.warning(f"**INDIRECT** — Competitor/sector mention ({reason})")
            else:
                st.error(f"**{label}** — Not actionable company news ({reason})")


def render_charts_and_results() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>Charts, Proof & Full Audit Numbers</h1>
            <p>Visual proof of why data cleaning mattered, how Big Move confidence scales across 364 firms, and all verified publication tables.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s30 = load_csv("EARN_FinData_Starter/outputs/step30/scaled_and_selective_accuracy_CLEAN_1TO1.csv")
    fr_sum = load_csv("final_research/results/earn_fusion_summary_comparison.csv")
    cf_ef = load_csv("final_research/results/earn_fusion_counterfactual_consistency.csv")

    st.subheader("1. Why Cleaning Data Came First (Two Eye-Opening Audits)")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Scraped Financial News Quality (`5,823` Articles)**")
        news_df = pd.DataFrame(
            {
                "Category": ["Irrelevant Noise (35.1%)", "Uncertain Match (23.6%)", "Direct Company News (22.0%)", "Indirect Peer News (19.4%)"],
                "Share (%)": [35.07, 23.56, 21.98, 19.39],
            }
        ).set_index("Category")
        st.bar_chart(news_df, height=220)
        st.caption("Only ~1 in 5 scraped news articles is directly about the target company.")

    with d2:
        st.markdown("**Kaggle Free EPS vs. Official SEC GAAP EPS (`1,201` Pairs)**")
        eps_df = pd.DataFrame(
            {
                "Category": ["Adjusted / Non-GAAP Mismatch (61.6%)", "Exact Match <= $0.02 (34.6%)", "Stock Split Restatement (3.8%)"],
                "Share (%)": [61.62, 34.55, 3.83],
            }
        ).set_index("Category")
        st.bar_chart(eps_df, height=220)
        st.caption("Because free Kaggle EPS often mixes non-GAAP numbers and lacks timestamps, we quarantined it.")

    st.subheader("2. Big Move Accuracy When Skipping Uncertain Days (364 Firms)")
    if not s30.empty:
        regime_map = {
            "46 News-Covered Firms (14,372 Train Pool)": "TrainScaled400_EvalNews46",
            "All 364 SEC Firms (Full Test Pool)": "TrainScaled400_EvalAll400",
        }
        c_reg, c_cov = st.columns([1.4, 2.0])
        chosen_reg_label = c_reg.selectbox("Which test group to inspect?", list(regime_map.keys()))
        chosen_reg = regime_map[chosen_reg_label]

        sub = s30[(s30["target"] == "Immediate_BigMover_Volatility") & (s30["regime"] == chosen_reg)].sort_values("coverage", ascending=False)
        cov_options = sorted(sub["coverage"].unique().tolist(), reverse=True)
        chosen_cov = c_cov.select_slider(
            "Filter only top-confidence picks (Move right = Fewer, More Confident Picks)",
            options=cov_options,
            value=0.25 if 0.25 in cov_options else cov_options[0],
            format_func=lambda x: "All Events (100%)" if x == 1.0 else f"Top {int(x*100)}% Confidence",
        )
        row = sub[sub["coverage"] == chosen_cov].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Big Move Accuracy", fmt_pct(row["accuracy"]))
        m2.metric("ROC-AUC Score", f"{row['roc_auc']:.3f}")
        m3.metric("Events Kept", f"{int(row['n_selected'])}", f"{row['actual_test_coverage']*100:.1f}% of test set")
        m4.metric("MCC Score", f"{row['mcc']:.3f}")

        bar_df = sub.assign(Tier=sub["coverage"].map(lambda c: "All (100%)" if c == 1.0 else f"Top {int(c*100)}%"))[["Tier", "accuracy", "roc_auc"]].rename(
            columns={"accuracy": "Accuracy", "roc_auc": "ROC-AUC"}
        ).set_index("Tier")
        st.bar_chart(bar_df, height=230)

    st.subheader("3. Paper Figures & Detailed Tables (Optional Deep Dive)")
    fig_tab1, fig_tab2, fig_tab3 = st.tabs(["9-Model Comparison Chart", "Stability & Calibration Chart", "Exact Tables & Citations"])

    with fig_tab1:
        p3 = FR_FIG / "fig_earn_ablation_comparison.png"
        if p3.exists():
            st.image(str(p3), caption="5-seed test ROC-AUC across all 9 model setups (random walk = 0.50 dashed line).", width="stretch")

    with fig_tab2:
        p4 = FR_FIG / "fig_calibration_and_cf_consistency.png"
        if p4.exists():
            st.image(str(p4), caption="Left: Rewording sensitivity drops sharply with CF training. Right: Big Move probability calibration.", width="stretch")
        p2 = FR_FIG / "fig_research_workflow.png"
        if p2.exists():
            st.image(str(p2), caption="End-to-end leak-free research & verification workflow.", width="stretch")

    with fig_tab3:
        with st.expander("Full 9-Way Model Table (5-Seed Mean, n = 231)"):
            if not fr_sum.empty:
                st.dataframe(
                    fr_sum[["target", "mode", "model", "acc_mean", "auc_mean", "ece_mean", "p_vs_0_5"]],
                    width="stretch",
                    hide_index=True,
                )
            st.caption("Note: `6_FinBERT_LSTM_EARN_Concat` achieves highest BigMover AUC (0.7055, p < 0.001 vs chance; paired p >= 0.55 vs baselines), while `8_Full_No_CF_Consistency` achieves best calibration (0.0451 ECE).")

        with st.expander("Counterfactual Rewording Table (n = 73 News-Covered Events)"):
            if not cf_ef.empty:
                st.dataframe(cf_ef, width="stretch", hide_index=True)
            st.caption("Caveat: Paraphrase regularization also dampens entity-swap (`0.0020` ImmDir) and sentiment-polarity probes (`0.1409 -> 0.0159`).")

        with st.expander("SEC Exhibit 99.1 Experiment (98.87% Text Coverage on 5-Day Drift)"):
            ex991_ab = load_csv("final_research/results/sec_ex991_pead_ablation.csv")
            if not ex991_ab.empty:
                st.dataframe(
                    ex991_ab[["model", "base_acc_mean", "ex991_acc_mean", "base_auc_mean", "ex991_auc_mean", "base_ece_mean", "ex991_ece_mean", "p_vs_0_5"]],
                    width="stretch",
                    hide_index=True,
                )
            st.caption(
                "Expanding post-filing text from 12.8% pre-filing news to 1,753/1,773 (98.87%) official SEC Exhibit 99.1 earnings press releases "
                "halves full-model calibration error (0.1588 -> 0.0759 ECE), while 5-day drift remains ~50–52% (p >= 0.62) without consensus estimates."
            )

        with st.expander("BibTeX Citation"):
            st.code(
                """@inproceedings{parihar2027earn,
  title={EARN-Fusion: Expectation-Aware Financial Reasoning with Counterfactual Consistency for Stock Prediction},
  author={Parihar, Prakhar},
  booktitle={Proceedings of the ACM International Conference on AI in Finance (ICAIF)},
  year={2027}
}""",
                language="bibtex",
            )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_sidebar_guide()

    tab_home, tab_live, tab_charts = st.tabs([
        "🏠 1. Simple Overview",
        "🤖 2. Try It Live",
        "📊 3. Charts & Details",
    ])

    with tab_home:
        render_simple_overview()
    with tab_live:
        render_live_demo()
    with tab_charts:
        render_charts_and_results()


if __name__ == "__main__":
    main()
