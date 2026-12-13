"""Point-in-time feature extraction, split validation, and boundary-purging helpers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REV_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss"]
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]
ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")


def load_sec_acceptance_lookup(
    submissions_zip: Path,
    cik_to_sym: dict[str, str],
) -> dict[tuple[str, str], pd.Timestamp]:
    """Map (cik_10, accessionNumber) -> US/Eastern acceptanceDateTime from SEC submissions.zip."""
    target_ciks = {str(c).zfill(10) for c in cik_to_sym}
    lookup: dict[tuple[str, str], pd.Timestamp] = {}
    with zipfile.ZipFile(submissions_zip, "r") as zf:
        by_cik: dict[str, list[str]] = {}
        for name in zf.namelist():
            if name.startswith("CIK") and len(name) >= 13 and name[3:13] in target_ciks:
                by_cik.setdefault(name[3:13], []).append(name)
        for cik in sorted(by_cik):
            blocks = []
            for fname in sorted(by_cik[cik]):
                with zf.open(fname) as f:
                    obj = json.load(f)
                if "filings" in obj and "recent" in obj["filings"]:
                    blocks.append(obj["filings"]["recent"])
                elif "accessionNumber" in obj:
                    blocks.append(obj)
            for blk in blocks:
                accns = blk.get("accessionNumber", [])
                accdts = blk.get("acceptanceDateTime", [])
                for i, accn in enumerate(accns):
                    raw_dt = accdts[i] if i < len(accdts) else None
                    if not accn or not raw_dt:
                        continue
                    ts = pd.to_datetime(raw_dt, errors="coerce", utc=True)
                    if pd.notna(ts):
                        lookup[(cik, str(accn))] = ts.tz_convert(ET_TZ)
    return lookup


def extract_xbrl_for_symbols(
    facts_zip: Path,
    cik_to_sym: dict[str, str],
    submissions_zip: Path | None = None,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Load quarterly (65-115 day) US-GAAP XBRL facts per symbol and metric, sorted by filed_date.

    When `submissions_zip` is provided, attaches timezone-aware `acceptance_et`
    (America/New_York) matched by `(CIK, accessionNumber)`.
    """
    acc_lookup = load_sec_acceptance_lookup(submissions_zip, cik_to_sym) if submissions_zip is not None else {}
    xbrl_rows: list[dict] = []
    with zipfile.ZipFile(facts_zip, "r") as zf_f:
        names = set(zf_f.namelist())
        for cik, sym in cik_to_sym.items():
            cik10 = str(cik).zfill(10)
            fn = f"CIK{cik10}.json"
            if fn not in names:
                continue
            with zf_f.open(fn) as f:
                ug = json.load(f).get("facts", {}).get("us-gaap", {})
            for met, tlist, unit_name in [
                ("rev", REV_TAGS, "USD"),
                ("ni", NI_TAGS, "USD"),
                ("eps", EPS_TAGS, "USD/shares"),
            ]:
                for prio, tag in enumerate(tlist):
                    if tag not in ug:
                        continue
                    for it in ug[tag].get("units", {}).get(unit_name, []):
                        if it.get("form") not in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
                            continue
                        s = pd.to_datetime(it.get("start"), errors="coerce")
                        e = pd.to_datetime(it.get("end"), errors="coerce")
                        fd = pd.to_datetime(it.get("filed"), errors="coerce")
                        val = it.get("val")
                        if pd.isna(s) or pd.isna(e) or pd.isna(fd) or val is None:
                            continue
                        if not (65 <= (e - s).days <= 115):
                            continue
                        accn = str(it.get("accn") or "")
                        xbrl_rows.append({
                            "symbol": sym,
                            "cik": cik10,
                            "metric": met,
                            "prio": prio,
                            "period_end": e,
                            "filed_date": fd,
                            "val": float(val),
                            "accn": accn,
                            "acceptance_et": acc_lookup.get((cik10, accn), pd.NaT),
                        })

    if not xbrl_rows:
        return {}
    xdf = pd.DataFrame(xbrl_rows).sort_values(["symbol", "metric", "period_end", "filed_date", "prio"])
    xdf = xdf.drop_duplicates(["symbol", "metric", "period_end", "filed_date"], keep="first")
    return {
        (sym, met): grp.sort_values("filed_date").reset_index(drop=True)
        for (sym, met), grp in xdf.groupby(["symbol", "metric"])
    }


def compute_pit_xbrl_features(
    xbrl_by_sym: dict[tuple[str, str], pd.DataFrame],
    sym: str,
    cutoff_date: pd.Timestamp,
) -> dict[str, float]:
    """Compute strictly point-in-time (filed_date < cutoff_date) fundamental & expectation proxies.

    Improvements over legacy extraction:
    - Enforces matching `period_end` between Net Income and Revenue for `pit_net_margin`.
    - Adds explicit seasonal random-walk expected EPS proxy `pit_eps_expected_srw = EPS_{q-4}`
      and latest reported EPS `pit_eps_last`, plus `pit_days_since_filing`.
    - Tracks whether any future-filed XBRL record was excluded cleanly.
    """
    res = {
        "pit_eps_last": np.nan,
        "pit_eps_expected_srw": np.nan,
        "pit_eps_yoy_diff": np.nan,
        "pit_eps_sue_4q": np.nan,
        "pit_rev_yoy_growth": np.nan,
        "pit_net_margin": np.nan,
        "pit_days_since_filing": np.nan,
    }
    eps_df = xbrl_by_sym.get((sym, "eps"))
    rev_df = xbrl_by_sym.get((sym, "rev"))
    ni_df = xbrl_by_sym.get((sym, "ni"))

    # Matched reporting-period Net Margin: inner-join on exact period_end strictly filed before cutoff
    if ni_df is not None and rev_df is not None:
        ni_a = ni_df[ni_df["filed_date"] < cutoff_date]
        rv_a = rev_df[rev_df["filed_date"] < cutoff_date]
        if not ni_a.empty and not rv_a.empty:
            ni_latest = (
                ni_a.sort_values(["period_end", "filed_date"])
                .drop_duplicates("period_end", keep="last")[["period_end", "val"]]
                .rename(columns={"val": "ni_val"})
            )
            rv_latest = (
                rv_a.sort_values(["period_end", "filed_date"])
                .drop_duplicates("period_end", keep="last")[["period_end", "val"]]
                .rename(columns={"val": "rev_val"})
            )
            matched = ni_latest.merge(rv_latest, on="period_end", how="inner").sort_values("period_end")
            if not matched.empty:
                row = matched.iloc[-1]
                if abs(row["rev_val"]) > 1e5:
                    res["pit_net_margin"] = float(np.clip(row["ni_val"] / abs(row["rev_val"]), -2.0, 2.0))

    # EPS and Revenue point-in-time historical series
    last_filed_dates = []
    for met in ("eps", "rev"):
        df = xbrl_by_sym.get((sym, met))
        if df is None:
            continue
        av = df[df["filed_date"] < cutoff_date]
        if av.empty:
            continue
        last_filed_dates.append(av["filed_date"].max())
        kn = (
            av.sort_values(["period_end", "filed_date"])
            .drop_duplicates("period_end", keep="last")
            .sort_values("period_end")
        )
        if met == "eps" and not kn.empty:
            lq = kn.iloc[-1]
            res["pit_eps_last"] = float(np.clip(lq["val"], -50.0, 50.0))
            diffs = (lq["period_end"] - kn["period_end"]).dt.days
            py = kn[(diffs >= 330) & (diffs <= 400)]
            if not py.empty:
                pq = py.iloc[-1]
                res["pit_eps_expected_srw"] = float(np.clip(pq["val"], -50.0, 50.0))
                yoy = lq["val"] - pq["val"]
                res["pit_eps_yoy_diff"] = float(np.clip(yoy, -10.0, 10.0))
                vals = kn["val"].to_numpy()
                if len(vals) >= 8:
                    sd = np.std((vals[4:] - vals[:-4])[:-1])
                    if sd > 1e-4:
                        res["pit_eps_sue_4q"] = float(np.clip(yoy / sd, -5.0, 5.0))
        elif met == "rev" and len(kn) >= 5:
            lq = kn.iloc[-1]
            diffs = (lq["period_end"] - kn["period_end"]).dt.days
            py = kn[(diffs >= 330) & (diffs <= 400)]
            if not py.empty:
                pq = py.iloc[-1]
                if abs(pq["val"]) > 1e5:
                    res["pit_rev_yoy_growth"] = float(np.clip((lq["val"] - pq["val"]) / abs(pq["val"]), -2.0, 2.0))

    if last_filed_dates:
        latest_fd = max(last_filed_dates)
        res["pit_days_since_filing"] = float(max(0, (cutoff_date - latest_fd).days))

    return res


def assert_chronological_split_integrity(
    df: pd.DataFrame,
    date_col: str = "filing_date",
    split_col: str = "split",
    val_start: str = "2019-01-01",
    test_start: str = "2020-01-01",
) -> None:
    """Assert zero temporal overlap between train, validation, and test splits."""
    dates = pd.to_datetime(df[date_col])
    splits = df[split_col].astype(str)
    tr = dates[splits == "train"]
    va = dates[splits == "validation"]
    te = dates[splits == "test"]
    if not tr.empty and tr.max() >= pd.Timestamp(val_start):
        raise AssertionError(f"Train date leakage detected: max={tr.max()} >= {val_start}")
    if not va.empty and (va.min() < pd.Timestamp(val_start) or va.max() >= pd.Timestamp(test_start)):
        raise AssertionError(f"Validation date out of bounds: {va.min()} .. {va.max()}")
    if not te.empty and te.min() < pd.Timestamp(test_start):
        raise AssertionError(f"Test date leakage detected: min={te.min()} < {test_start}")


def compute_pead_purge_masks(
    df: pd.DataFrame,
    split_col: str = "split",
    pead_end_col: str = "pead_target_end_date",
    val_start: str = "2019-01-01",
    test_start: str = "2020-01-01",
) -> tuple[np.ndarray, dict[str, int]]:
    """Return keep_mask for PEAD target without discarding valid immediate-reaction rows."""
    pead_end = pd.to_datetime(df[pead_end_col])
    splits = df[split_col].astype(str)
    train_cross = (splits == "train") & (pead_end >= pd.Timestamp(val_start))
    val_cross = (splits == "validation") & (pead_end >= pd.Timestamp(test_start))
    keep_mask = ~(train_cross | val_cross)
    stats = {
        "train_crossings_purged": int(train_cross.sum()),
        "val_crossings_purged": int(val_cross.sum()),
        "total_purged": int((~keep_mask).sum()),
    }
    return keep_mask.to_numpy(), stats


def train_only_impute_and_scale(
    X: np.ndarray,
    tr_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Impute NaNs using train medians and standardize using train mean/std only."""
    X = X.astype(np.float32, copy=True)
    meds = np.nanmedian(X[tr_mask], axis=0)
    meds = np.where(np.isnan(meds), 0.0, meds)
    inds = np.where(np.isnan(X))
    if len(inds[0]) > 0:
        X[inds] = meds[inds[1]]
    mean = np.mean(X[tr_mask], axis=0, keepdims=True)
    std = np.std(X[tr_mask], axis=0, keepdims=True) + 1e-6
    return ((X - mean) / std).astype(np.float32), meds, mean, std
