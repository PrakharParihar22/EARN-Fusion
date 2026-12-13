import json
import lzma
from pathlib import Path
import numpy as np
import pandas as pd

from step20_news_relevance_filter import classify

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "step22"
OUT.mkdir(parents=True, exist_ok=True)

YEARS = [2017, 2018, 2019, 2020]


def load_all_historical_news(target_symbols: set[str]) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        path = DATA / "historical_news" / f"{year}_processed.json.xz"
        if not path.exists():
            continue
        with lzma.open(path, "rt", encoding="utf-8") as f:
            records = json.load(f, parse_constant=lambda _: None)
        if isinstance(records, dict):
            list_keys = [k for k, v in records.items() if isinstance(v, list)]
            records = records[list_keys[0]] if list_keys else [records]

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
            pub_ts = pd.to_datetime(pub_raw, errors="coerce", utc=True)
            if pd.isna(pub_ts):
                continue
            pub_date = pub_ts.tz_localize(None).normalize()

            title = str(rec.get("title") or "").strip()
            maintext = str(rec.get("maintext") or "").strip()
            if not title and not maintext:
                continue

            sentiment = rec.get("sentiment") if isinstance(rec.get("sentiment"), dict) else {}
            for sym in set(matched_syms):
                rows.append({
                    "symbol": sym,
                    "publish_date": pub_date,
                    "publish_ts": str(pub_raw),
                    "title": title,
                    "maintext": maintext,
                    "has_maintext": bool(maintext),
                    "url": str(rec.get("url") or "").strip(),
                    "source_domain": str(rec.get("source_domain") or "").strip(),
                    "vendor_sent_pos": sentiment.get("positive", np.nan),
                    "vendor_sent_neu": sentiment.get("neutral", np.nan),
                    "vendor_sent_neg": sentiment.get("negative", np.nan),
                })

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["symbol", "publish_date", "title"]).reset_index(drop=True)
    return df


def build_split_corrected_prices(symbols: set[str]) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(DATA / "stock_prices_latest.csv", chunksize=250_000, low_memory=False):
        chunk.columns = chunk.columns.str.strip().str.lower()
        chunk["symbol"] = chunk["symbol"].astype(str).str.strip().str.upper()
        part = chunk[chunk["symbol"].isin(symbols)].copy()
        if not part.empty:
            parts.append(part)

    prices = pd.concat(parts, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    for col in ["open", "high", "low", "close", "close_adjusted", "volume", "split_coefficient"]:
        if col in prices.columns:
            prices[col] = pd.to_numeric(prices[col], errors="coerce")

    prices = prices.dropna(subset=["symbol", "date", "close"]).sort_values(["symbol", "date"])
    prices = prices.drop_duplicates(subset=["symbol", "date"], keep="first").reset_index(drop=True)

    prices["previous_close"] = prices.groupby("symbol")["close"].shift(1)
    prices["previous_adjusted"] = prices.groupby("symbol")["close_adjusted"].shift(1)
    prices["raw_return"] = prices["close"] / prices["previous_close"] - 1.0
    prices["vendor_adjusted_return"] = prices["close_adjusted"] / prices["previous_adjusted"] - 1.0
    prices["split_corrected_return"] = (
        prices["close"] * prices["split_coefficient"].fillna(1.0) / prices["previous_close"] - 1.0
    )
    prices["vendor_disagreement"] = (
        prices["split_corrected_return"] - prices["vendor_adjusted_return"]
    ).abs()
    prices["extreme_after_correction"] = prices["split_corrected_return"].abs() > 0.30
    return prices


def main():
    earn_raw = pd.read_csv(DATA / "earnings_latest.csv", low_memory=False)
    earn_raw["symbol"] = earn_raw["symbol"].astype(str).str.strip().str.upper()
    earn_raw["event_date"] = pd.to_datetime(earn_raw["date"], errors="coerce").dt.normalize()
    earn_raw["actual_eps"] = pd.to_numeric(earn_raw["eps"], errors="coerce")
    earn_raw["expected_eps"] = pd.to_numeric(earn_raw["eps_est"], errors="coerce")
    earn_raw["release_time"] = (
        earn_raw["release_time"].astype("string").str.strip().str.lower().fillna("unknown")
    )
    earn_raw.loc[~earn_raw["release_time"].isin(["pre", "post"]), "release_time"] = "unknown"
    earn_raw = earn_raw.dropna(subset=["symbol", "event_date"]).copy()
    is_dup = earn_raw.duplicated(["symbol", "event_date"], keep=False)
    earn_clean = earn_raw.loc[~is_dup].copy()

    earn_symbols = set(earn_clean["symbol"].unique())
    news_df = load_all_historical_news(earn_symbols)
    print("Matched historical news rows across all earnings symbols:", len(news_df), "| symbols:", news_df["symbol"].nunique())

    # Apply Step 20 v2 relevance classification
    rel = news_df.apply(classify, axis=1, result_type="expand")
    rel.columns = [
        "predicted_label",
        "prediction_reason",
        "headline_body_overlap",
        "headline_lead_overlap",
    ]
    news_df = pd.concat([news_df, rel], axis=1)
    news_df.to_csv(OUT / "all_news_classified_2017_2020.csv", index=False)
    print("\nNews relevance distribution (all symbols):")
    print(news_df["predicted_label"].value_counts().to_string())

    news_symbols = set(news_df["symbol"].unique())
    prices = build_split_corrected_prices(news_symbols)
    price_symbols = set(prices["symbol"].unique())
    valid_symbols = sorted(news_symbols & price_symbols)
    print(f"\nSymbols with earnings + news + prices: {len(valid_symbols)}")

    # Compute rolling market features (strictly up to entry_date)
    g = prices.groupby("symbol")
    prices["return_1d"] = prices["split_corrected_return"]
    for w in [3, 5, 10, 20]:
        prices[f"momentum_{w}d"] = g["split_corrected_return"].transform(
            lambda s: (1.0 + s).rolling(w, min_periods=w).apply(np.prod, raw=True) - 1.0
        )
        prices[f"volatility_{w}d"] = g["split_corrected_return"].transform(
            lambda s: s.rolling(w, min_periods=w).std()
        )
    if "volume" in prices.columns:
        vol_ma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
        prices["volume_ratio_20d"] = prices["volume"] / vol_ma20.replace(0, np.nan)
    prices.to_csv(OUT / "news_universe_prices_clean.csv", index=False)

    stock_data = {
        sym: grp.sort_values("date").reset_index(drop=True)
        for sym, grp in prices.groupby("symbol")
    }

    sub_earn = earn_clean[earn_clean["symbol"].isin(valid_symbols)].sort_values(["event_date", "symbol"]).copy()
    event_rows = []
    for _, ev in sub_earn.iterrows():
        sym = ev["symbol"]
        ed = ev["event_date"]
        stock = stock_data.get(sym)
        if stock is None:
            continue
        # Find exact event trading day or first trading day >= event_date, then strictly next trading day as entry_date
        after_idx = stock.index[stock["date"] > ed]
        if len(after_idx) < 2:
            continue
        i_entry = int(after_idx[0])
        i_exit = int(after_idx[1])
        entry = stock.iloc[i_entry]
        exit_day = stock.iloc[i_exit]
        gap1 = (entry["date"] - ed).days
        gap2 = (exit_day["date"] - entry["date"]).days
        if gap1 > 5 or gap2 > 5:
            continue
        if pd.isna(exit_day["split_corrected_return"]) or abs(exit_day["split_corrected_return"]) > 0.30:
            continue

        row = ev.to_dict()
        row["entry_date"] = entry["date"]
        row["exit_date"] = exit_day["date"]
        row["post_event_return"] = float(exit_day["split_corrected_return"])
        row["post_event_direction"] = int(exit_day["split_corrected_return"] > 0)
        row["return_1d"] = entry["return_1d"]
        for w in [3, 5, 10, 20]:
            row[f"momentum_{w}d"] = entry[f"momentum_{w}d"]
            row[f"volatility_{w}d"] = entry[f"volatility_{w}d"]
        row["volume_ratio_20d"] = entry.get("volume_ratio_20d", np.nan)
        row["eps_surprise_abs"] = (
            row["actual_eps"] - row["expected_eps"]
            if pd.notna(row["actual_eps"]) and pd.notna(row["expected_eps"])
            else np.nan
        )
        row["point_in_time_verified"] = False
        event_rows.append(row)

    events_df = pd.DataFrame(event_rows)
    # Chronological split: train < 2019-01-01, val 2019-01-01..2019-12-31, test >= 2020-01-01 (covers 2017-2020 news window!)
    events_df["split"] = np.where(
        events_df["entry_date"] < "2019-01-01",
        "train",
        np.where(events_df["entry_date"] < "2020-01-01", "validation", "test"),
    )

    # Align prior DIRECT and DIRECT+INDIRECT news strictly < entry_date
    for tag, allowed in [("direct", {"DIRECT"}), ("relevant", {"DIRECT", "INDIRECT"}), ("all", {"DIRECT", "INDIRECT", "IRRELEVANT", "UNCERTAIN"})]:
        sub_n = news_df[news_df["predicted_label"].isin(allowed)]
        lookup = {
            s: grp["publish_date"].to_numpy(dtype="datetime64[ns]")
            for s, grp in sub_n.groupby("symbol")
        }
        for d in [7, 14, 30]:
            counts = []
            for _, r in events_df.iterrows():
                dates = lookup.get(r["symbol"], np.array([], dtype="datetime64[ns]"))
                cutoff = np.datetime64(pd.Timestamp(r["entry_date"]).to_datetime64())
                lower = cutoff - np.timedelta64(d, "D")
                counts.append(int(((dates >= lower) & (dates < cutoff)).sum()))
            events_df[f"{tag}_news_{d}d_count"] = counts
            events_df[f"has_{tag}_news_{d}d"] = np.array(counts) > 0

    events_df.to_csv(OUT / "news_aligned_earnings_events.csv", index=False)

    print("\n=== NEWS-ALIGNED EARNINGS UNIVERSE SUMMARY ===")
    print("Total clean events:", len(events_df), "| symbols:", events_df["symbol"].nunique())
    in_window = events_df[(events_df["entry_date"] >= "2017-01-01") & (events_df["entry_date"] <= "2020-12-31")]
    print("Events in 2017-2020 news window:", len(in_window))
    for col in ["has_all_news_7d", "has_relevant_news_7d", "has_direct_news_7d", "has_all_news_30d", "has_relevant_news_30d", "has_direct_news_30d"]:
        print(f"  {col}: {int(events_df[col].sum())} total | by split:",
              events_df.groupby("split")[col].sum().to_dict())


if __name__ == "__main__":
    main()
