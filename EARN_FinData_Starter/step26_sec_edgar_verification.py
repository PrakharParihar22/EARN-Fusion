import json
import re
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
S39 = ROOT / "outputs" / "step23"
OUT = ROOT / "outputs" / "step26"
OUT.mkdir(parents=True, exist_ok=True)

SUB_ZIP = DATA / "submissions.zip"
FACTS_ZIP = DATA / "companyfacts.zip"
ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")


def build_ticker_to_cik_map(target_tickers: set[str]) -> dict[str, dict]:
    cache_path = OUT / "ticker_cik_map.csv"
    if cache_path.exists():
        cdf = pd.read_csv(cache_path, dtype={"cik": str})
        if target_tickers.issubset(set(cdf["symbol"])):
            return {
                r["symbol"]: {"cik": r["cik"], "name": r["entity_name"]}
                for _, r in cdf.iterrows()
            }

    with zipfile.ZipFile(FACTS_ZIP, "r") as zf_facts:
        fact_ciks = [n for n in zf_facts.namelist() if n.startswith("CIK") and n.endswith(".json")]

    mapping = {}
    ticker_pat = re.compile(rb'"tickers"\s*:\s*(\[[^\]]*\])')
    name_pat = re.compile(rb'"name"\s*:\s*"([^"]*)"')

    with zipfile.ZipFile(SUB_ZIP, "r") as zf_sub:
        sub_names = set(zf_sub.namelist())
        for fname in fact_ciks:
            if fname not in sub_names:
                continue
            with zf_sub.open(fname) as f:
                head = f.read(4096)
            m = ticker_pat.search(head)
            if not m:
                continue
            try:
                tlist = json.loads(m.group(1).decode("utf-8", errors="ignore"))
            except Exception:
                continue
            upper_tickers = [str(t).upper().strip() for t in tlist]
            matched = target_tickers & set(upper_tickers)
            if not matched:
                continue
            nm = name_pat.search(head)
            ename = nm.group(1).decode("utf-8", errors="ignore") if nm else ""
            cik_str = fname.replace("CIK", "").replace(".json", "")
            for sym in matched:
                # Keep first / primary if multiple
                if sym not in mapping:
                    mapping[sym] = {"cik": cik_str, "name": ename}
            if len(mapping) == len(target_tickers):
                break

    # Fallback: check remaining submissions if any ticker wasn't matched in companyfacts subset
    missing = target_tickers - set(mapping.keys())
    if missing:
        print(f"Checking remaining submissions for {len(missing)} unmatched tickers: {sorted(missing)}")
        with zipfile.ZipFile(SUB_ZIP, "r") as zf_sub:
            for fname in zf_sub.namelist():
                if not (fname.startswith("CIK") and fname.endswith(".json") and "-submissions-" not in fname):
                    continue
                if fname in fact_ciks:
                    continue
                with zf_sub.open(fname) as f:
                    head = f.read(4096)
                m = ticker_pat.search(head)
                if not m:
                    continue
                try:
                    tlist = json.loads(m.group(1).decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                upper_tickers = [str(t).upper().strip() for t in tlist]
                matched = missing & set(upper_tickers)
                if matched:
                    nm = name_pat.search(head)
                    ename = nm.group(1).decode("utf-8", errors="ignore") if nm else ""
                    cik_str = fname.replace("CIK", "").replace(".json", "")
                    for sym in matched:
                        mapping[sym] = {"cik": cik_str, "name": ename}
                    missing -= matched
                    if not missing:
                        break

    rows = [{"symbol": s, "cik": v["cik"], "entity_name": v["name"]} for s, v in sorted(mapping.items())]
    pd.DataFrame(rows).to_csv(cache_path, index=False)
    print(f"Mapped {len(mapping)}/{len(target_tickers)} tickers to SEC CIKs.")
    return mapping


def classify_et_session(acc_str: str):
    if not acc_str:
        return None, "unknown"
    try:
        dt_utc = pd.to_datetime(acc_str, utc=True)
        dt_et = dt_utc.tz_convert(ET_TZ)
        hhmm = dt_et.hour * 60 + dt_et.minute
        if hhmm < 9 * 60 + 30:
            sess = "pre"
        elif hhmm < 16 * 60:
            sess = "intraday"
        else:
            sess = "post"
        return dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"), sess
    except Exception:
        return None, "unknown"


def extract_filings_for_ciks(cik_map: dict[str, dict]) -> pd.DataFrame:
    cik_to_syms = {}
    for sym, info in cik_map.items():
        cik_to_syms.setdefault(info["cik"], []).append(sym)

    rows = []
    with zipfile.ZipFile(SUB_ZIP, "r") as zf_sub:
        all_names = zf_sub.namelist()
        by_cik_files = {}
        for n in all_names:
            if not n.startswith("CIK"):
                continue
            cik_part = n[3:13]
            if cik_part in cik_to_syms:
                by_cik_files.setdefault(cik_part, []).append(n)

        for cik, flist in by_cik_files.items():
            syms = cik_to_syms[cik]
            blocks = []
            for fname in sorted(flist):
                with zf_sub.open(fname) as f:
                    obj = json.load(f)
                if "filings" in obj and "recent" in obj["filings"]:
                    blocks.append(obj["filings"]["recent"])
                elif "accessionNumber" in obj:
                    blocks.append(obj)

            for blk in blocks:
                forms = blk.get("form", [])
                fdates = blk.get("filingDate", [])
                rdates = blk.get("reportDate", [])
                accdts = blk.get("acceptanceDateTime", [])
                items_list = blk.get("items", [])
                accns = blk.get("accessionNumber", [])
                for i, form in enumerate(forms):
                    if form not in {"8-K", "8-K/A", "10-Q", "10-Q/A", "10-K", "10-K/A"}:
                        continue
                    items_val = items_list[i] if i < len(items_list) else ""
                    if isinstance(items_val, list):
                        items_str = ",".join(str(x) for x in items_val)
                    else:
                        items_str = str(items_val or "")
                    is_202 = "2.02" in items_str
                    acc_raw = accdts[i] if i < len(accdts) else ""
                    et_str, sess = classify_et_session(acc_raw)
                    fdate = fdates[i] if i < len(fdates) else ""
                    rdate = rdates[i] if i < len(rdates) else ""
                    accn = accns[i] if i < len(accns) else ""
                    for sym in syms:
                        rows.append({
                            "symbol": sym,
                            "cik": cik,
                            "form": form,
                            "is_item_202": is_202,
                            "items": items_str,
                            "filing_date": fdate,
                            "report_date": rdate,
                            "acceptance_utc": acc_raw,
                            "acceptance_et": et_str,
                            "sec_session": sess,
                            "accession_number": accn,
                        })

    df = pd.DataFrame(rows)
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df = df.drop_duplicates(subset=["symbol", "accession_number"]).reset_index(drop=True)
    return df


def extract_gaap_eps_for_ciks(cik_map: dict[str, dict]) -> pd.DataFrame:
    cik_to_syms = {}
    for sym, info in cik_map.items():
        cik_to_syms.setdefault(info["cik"], []).append(sym)

    eps_tags = [
        ("EarningsPerShareDiluted", "GAAP_diluted"),
        ("EarningsPerShareBasicAndDiluted", "GAAP_basic_and_diluted"),
        ("EarningsPerShareBasic", "GAAP_basic"),
    ]

    rows = []
    with zipfile.ZipFile(FACTS_ZIP, "r") as zf_facts:
        names = set(zf_facts.namelist())
        for cik, syms in cik_to_syms.items():
            fname = f"CIK{cik}.json"
            if fname not in names:
                continue
            with zf_facts.open(fname) as f:
                obj = json.load(f)
            us_gaap = obj.get("facts", {}).get("us-gaap", {})
            for tag, basis_lbl in eps_tags:
                if tag not in us_gaap:
                    continue
                units = us_gaap[tag].get("units", {})
                items = units.get("USD/shares", [])
                for it in items:
                    form = it.get("form", "")
                    if form not in {"10-Q", "10-K", "10-Q/A", "10-K/A", "8-K"}:
                        continue
                    s_dt = pd.to_datetime(it.get("start"), errors="coerce")
                    e_dt = pd.to_datetime(it.get("end"), errors="coerce")
                    f_dt = pd.to_datetime(it.get("filed"), errors="coerce")
                    if pd.isna(s_dt) or pd.isna(e_dt) or pd.isna(f_dt):
                        continue
                    dur = (e_dt - s_dt).days
                    # Keep quarterly (~80-105d) or annual (~350-380d) observations
                    if not ((65 <= dur <= 115) or (340 <= dur <= 385)):
                        continue
                    for sym in syms:
                        rows.append({
                            "symbol": sym,
                            "cik": cik,
                            "tag": tag,
                            "basis": basis_lbl,
                            "period_start": s_dt,
                            "period_end": e_dt,
                            "duration_days": dur,
                            "is_quarterly": 65 <= dur <= 115,
                            "filed_date": f_dt,
                            "form": form,
                            "fp": it.get("fp", ""),
                            "fy": it.get("fy", np.nan),
                            "accn": it.get("accn", ""),
                            "sec_gaap_eps": float(it["val"]),
                        })

    df = pd.DataFrame(rows)
    return df


def main():
    events = pd.read_csv(S39 / "audited_news_aligned_events.csv")
    events["event_date"] = pd.to_datetime(events["event_date"])
    events["entry_date"] = pd.to_datetime(events["entry_date"])
    target_syms = set(events["symbol"].unique())

    cik_map = build_ticker_to_cik_map(target_syms)
    filings = extract_filings_for_ciks(cik_map)
    gaap_eps = extract_gaap_eps_for_ciks(cik_map)

    filings.to_csv(OUT / "sec_filings_extracted.csv", index=False)
    gaap_eps.to_csv(OUT / "sec_gaap_eps_extracted.csv", index=False)

    # Match each event to SEC 8-K Item 2.02 (preferred) or 10-Q/10-K within [-2, +5] days of event_date
    filings_8k = filings[filings["is_item_202"]].copy()
    filings_by_sym = {s: grp for s, grp in filings.groupby("symbol")}
    f8k_by_sym = {s: grp for s, grp in filings_8k.groupby("symbol")}

    # Quarterly GAAP EPS preferred; keep earliest filing after period end & near event_date
    eps_q = gaap_eps[gaap_eps["is_quarterly"]].copy()
    eps_by_sym = {s: grp for s, grp in eps_q.groupby("symbol")}

    matched_rows = []
    for _, ev in events.iterrows():
        row = ev.to_dict()
        sym = row["symbol"]
        ed = row["event_date"]

        row["sec_cik"] = cik_map.get(sym, {}).get("cik", "")
        row["sec_8k_202_found"] = False
        row["sec_filing_form"] = ""
        row["sec_filing_date"] = pd.NaT
        row["sec_acceptance_et"] = ""
        row["sec_release_session"] = "unknown"
        row["sec_accession_number"] = ""
        row["sec_timing_safe_for_entry"] = False

        # Prefer Item 2.02 8-K within [-2, +3] days of event_date
        cand_8k = f8k_by_sym.get(sym)
        best_f = None
        if cand_8k is not None:
            diff = (cand_8k["filing_date"] - ed).dt.days
            win = cand_8k[(diff >= -2) & (diff <= 3)].copy()
            if not win.empty:
                win["abs_diff"] = (win["filing_date"] - ed).abs()
                best_f = win.sort_values(["abs_diff", "acceptance_utc"]).iloc[0]
                row["sec_8k_202_found"] = True

        # Fallback: 8-K (any) or 10-Q / 10-K within [-1, +3] days
        if best_f is None and sym in filings_by_sym:
            cand_all = filings_by_sym[sym]
            diff = (cand_all["filing_date"] - ed).dt.days
            win = cand_all[(diff >= -1) & (diff <= 3)].copy()
            if not win.empty:
                win["abs_diff"] = (win["filing_date"] - ed).abs()
                best_f = win.sort_values(["abs_diff", "acceptance_utc"]).iloc[0]

        if best_f is not None:
            row["sec_filing_form"] = best_f["form"]
            row["sec_filing_date"] = best_f["filing_date"]
            row["sec_acceptance_et"] = best_f["acceptance_et"] or ""
            row["sec_release_session"] = best_f["sec_session"]
            row["sec_accession_number"] = best_f["accession_number"]
            if pd.notna(best_f["filing_date"]):
                # Entry date is strictly after SEC filing date (or same day if pre-market)
                row["sec_timing_safe_for_entry"] = bool(row["entry_date"] > best_f["filing_date"])

        # Match SEC GAAP Diluted EPS (earliest filing on/after event_date within [0, 60] days, period_end within [-75, +5] days of event_date)
        row["sec_gaap_diluted_eps"] = np.nan
        row["sec_gaap_basic_eps"] = np.nan
        row["sec_gaap_filed_date"] = pd.NaT
        row["sec_gaap_period_end"] = pd.NaT
        row["sec_gaap_form"] = ""
        row["sec_eps_matches_kaggle_exact"] = False

        cand_eps = eps_by_sym.get(sym)
        if cand_eps is not None:
            f_diff = (cand_eps["filed_date"] - ed).dt.days
            p_diff = (ed - cand_eps["period_end"]).dt.days
            sub_e = cand_eps[(f_diff >= -2) & (f_diff <= 65) & (p_diff >= -5) & (p_diff <= 75)].copy()
            if not sub_e.empty:
                # Earliest filing, most recent period_end
                sub_e = sub_e.sort_values(["filed_date", "period_end"], ascending=[True, False])
                dil = sub_e[sub_e["basis"].isin(["GAAP_diluted", "GAAP_basic_and_diluted"])]
                bas = sub_e[sub_e["basis"].isin(["GAAP_basic", "GAAP_basic_and_diluted"])]
                if not dil.empty:
                    drow = dil.iloc[0]
                    row["sec_gaap_diluted_eps"] = drow["sec_gaap_eps"]
                    row["sec_gaap_filed_date"] = drow["filed_date"]
                    row["sec_gaap_period_end"] = drow["period_end"]
                    row["sec_gaap_form"] = drow["form"]
                if not bas.empty:
                    row["sec_gaap_basic_eps"] = bas.iloc[0]["sec_gaap_eps"]
                if pd.notna(row["actual_eps"]) and pd.notna(row["sec_gaap_diluted_eps"]):
                    row["sec_eps_matches_kaggle_exact"] = bool(
                        np.isclose(row["actual_eps"], row["sec_gaap_diluted_eps"], atol=0.02)
                    )

        matched_rows.append(row)

    out_df = pd.DataFrame(matched_rows)
    out_df["sec_gaap_minus_kaggle_actual"] = out_df["sec_gaap_diluted_eps"] - out_df["actual_eps"]
    out_df.to_csv(OUT / "sec_verified_earnings_audit.csv", index=False)

    # Summary stats
    has_8k_202 = int(out_df["sec_8k_202_found"].sum())
    has_any_sec = int((out_df["sec_filing_form"] != "").sum())
    known_kaggle = out_df["release_time"].isin(["pre", "post"])
    both_known = known_kaggle & out_df["sec_release_session"].isin(["pre", "post"])
    agree = int((out_df.loc[both_known, "release_time"] == out_df.loc[both_known, "sec_release_session"]).sum())
    unknown_rescued = int((~known_kaggle & out_df["sec_release_session"].isin(["pre", "post"])).sum())
    has_gaap = int(out_df["sec_gaap_diluted_eps"].notna().sum())
    exact_eps = int(out_df["sec_eps_matches_kaggle_exact"].sum())

    summary = {
        "total_events": len(out_df),
        "ciks_mapped": len(cik_map),
        "events_with_sec_8k_item_202": has_8k_202,
        "events_with_any_sec_filing_window": has_any_sec,
        "events_sec_session_pre_or_post": int(out_df["sec_release_session"].isin(["pre", "post"]).sum()),
        "events_sec_session_intraday": int((out_df["sec_release_session"] == "intraday").sum()),
        "kaggle_vs_sec_release_session_overlap": int(both_known.sum()),
        "kaggle_vs_sec_release_session_agree": agree,
        "kaggle_vs_sec_agreement_pct": round(100.0 * agree / max(1, int(both_known.sum())), 2),
        "kaggle_unknown_release_time_rescued_by_sec": unknown_rescued,
        "events_sec_timing_safe_for_entry": int(out_df["sec_timing_safe_for_entry"].sum()),
        "events_with_sec_gaap_diluted_eps": has_gaap,
        "events_kaggle_actual_matches_sec_gaap_within_0_02": exact_eps,
        "gaap_match_rate_pct": round(100.0 * exact_eps / max(1, has_gaap), 2),
    }
    pd.DataFrame([summary]).to_csv(OUT / "sec_verification_summary.csv", index=False)

    # Crosstab Kaggle release_time vs SEC session
    ct = pd.crosstab(out_df["release_time"], out_df["sec_release_session"], margins=True)
    ct.to_csv(OUT / "sec_release_time_comparison.csv")

    print("=== STEP 26: SEC EDGAR BULK VERIFICATION SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\n=== KAGGLE release_time vs SEC EDGAR acceptanceDateTime (ET) ===")
    print(ct.to_string())


if __name__ == "__main__":
    main()
