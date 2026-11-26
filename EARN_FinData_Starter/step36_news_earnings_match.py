import json
import lzma
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NEWS_DIR = ROOT / "data" / "historical_news"
MANIFEST = ROOT / "outputs" / "step32" / "sequence_metadata.csv"
OUT = ROOT / "outputs" / "step36"
OUT.mkdir(parents=True, exist_ok=True)

YEARS = [2017, 2018, 2019, 2020]
ALLOWED_FIELDS = {
    "date_publish",
    "title",
    "maintext",
    "mentioned_companies",
    "source_domain",
    "url",
    "sentiment",
}

events = pd.read_csv(MANIFEST)
events["symbol"] = events["symbol"].astype(str).str.upper().str.strip()
events["entry_date"] = pd.to_datetime(events["entry_date"]).dt.normalize()
target_symbols = set(events["symbol"].unique())

print("=== STEP 36: HISTORICAL NEWS-EARNINGS MATCH ===")
print("Target earnings events:", len(events))
print("Target companies:", len(target_symbols))

news_rows = []
total_raw_articles = 0
unparsed_dates = 0

for year in YEARS:
    path = NEWS_DIR / f"{year}_processed.json.xz"
    if not path.exists():
        print(f"Missing file: {path.name}")
        continue

    with lzma.open(path, "rt", encoding="utf-8") as f:
        records = json.load(f, parse_constant=lambda _: None)

    if isinstance(records, dict):
        list_keys = [k for k, v in records.items() if isinstance(v, list)]
        records = records[list_keys[0]] if list_keys else [records]

    total_raw_articles += len(records)

    for rec in records:
        if not isinstance(rec, dict):
            continue

        mentioned = rec.get("mentioned_companies") or []
        if not isinstance(mentioned, list):
            continue

        matched_syms = [
            str(s).upper().strip()
            for s in mentioned
            if isinstance(s, str) and str(s).upper().strip() in target_symbols
        ]
        if not matched_syms:
            continue

        pub_raw = rec.get("date_publish")
        if not pub_raw:
            unparsed_dates += 1
            continue

        # Normalize to timezone-naive calendar date (UTC normalized)
        pub_ts = pd.to_datetime(pub_raw, errors="coerce", utc=True)
        if pd.isna(pub_ts):
            unparsed_dates += 1
            continue
        pub_date = pub_ts.tz_localize(None).normalize()

        title = str(rec.get("title") or "").strip()
        maintext = str(rec.get("maintext") or "").strip()
        if not title and not maintext:
            continue

        sentiment = rec.get("sentiment") if isinstance(rec.get("sentiment"), dict) else {}

        for sym in set(matched_syms):
            news_rows.append({
                "symbol": sym,
                "publish_date": pub_date,
                "publish_ts": str(pub_raw),
                "title": title,
                "has_maintext": bool(maintext),
                "url": str(rec.get("url") or "").strip(),
                "source_domain": str(rec.get("source_domain") or "").strip(),
                "vendor_sent_pos": sentiment.get("positive", np.nan),
                "vendor_sent_neu": sentiment.get("neutral", np.nan),
                "vendor_sent_neg": sentiment.get("negative", np.nan),
            })

news_df = pd.DataFrame(news_rows)
if news_df.empty:
    raise ValueError("No matching news articles found for target symbols.")

before_dedup = len(news_df)
news_df = news_df.drop_duplicates(subset=["symbol", "publish_date", "title"]).copy()

print("\n=== ARCHIVE EXTRACTION SUMMARY ===")
print("Total articles scanned (2017-2020):", total_raw_articles)
print("Matched symbol-article pairs (raw):", before_dedup)
print("Unique symbol-date-title pairs:", len(news_df))
print("Skipped due to missing/invalid date_publish:", unparsed_dates)
print("Unique matched symbols:", news_df["symbol"].nunique())
print("Date range:", news_df["publish_date"].min().date(), "to", news_df["publish_date"].max().date())

# Lookup dictionary for fast trailing window alignment
news_lookup = {
    sym: grp["publish_date"].to_numpy(dtype="datetime64[ns]")
    for sym, grp in news_df.groupby("symbol")
}

aligned_records = []
for _, ev in events.iterrows():
    row = ev.to_dict()
    dates = news_lookup.get(row["symbol"], np.array([], dtype="datetime64[ns]"))
    cutoff = np.datetime64(row["entry_date"].to_datetime64())

    for d in [1, 3, 7, 14, 30]:
        lower = cutoff - np.timedelta64(d, "D")
        # Strict inequality (< cutoff) prevents same-day post-close lookahead
        cnt = int(((dates >= lower) & (dates < cutoff)).sum())
        row[f"articles_prior_{d}d"] = cnt
        row[f"has_news_prior_{d}d"] = cnt > 0

    aligned_records.append(row)

aligned_df = pd.DataFrame(aligned_records)

print("\n=== COVERAGE BY CHRONOLOGICAL SPLIT ===")
for split_name in ["train", "validation", "test"]:
    grp = aligned_df[aligned_df["split"] == split_name]
    print(f"\n{split_name.upper()} (n={len(grp)})")
    for d in [1, 3, 7, 14, 30]:
        hits = int(grp[f"has_news_prior_{d}d"].sum())
        pct = (hits / len(grp) * 100) if len(grp) else 0.0
        print(f"  Prior {d:2d}d: {hits:4d} events ({pct:5.1f}%)")

print("\n=== TOP 15 COMPANIES BY 7-DAY NEWS COVERAGE ===")
comp_cov = (
    aligned_df.groupby("symbol")
    .agg(
        total_events=("symbol", "size"),
        events_with_7d_news=("has_news_prior_7d", "sum"),
        total_7d_articles=("articles_prior_7d", "sum"),
    )
    .sort_values(["events_with_7d_news", "total_7d_articles"], ascending=False)
)
print(comp_cov.head(15).to_string())

# Save filtered clean articles (zero price leakage columns) and coverage audit
news_df.to_csv(OUT / "filtered_historical_news_2017_2020.csv", index=False)
aligned_df.to_csv(OUT / "event_news_alignment_AUDIT.csv", index=False)
comp_cov.to_csv(OUT / "company_news_coverage_2017_2020.csv")

print("\nSaved outputs to:", OUT.resolve())
print("All price columns stripped. No training files modified.")