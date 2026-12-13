"""Polite, resumable SEC EDGAR Form 8-K Exhibit 99.1 press-release fetcher for Track 2 events.

Solves Bottleneck 2 (post-announcement text sparsity) by retrieving official SEC
Exhibit 99.1 earnings press releases for all 1,773 1-to-1 Item 2.02 events in
`final_research/results/earn_fusion_events_table.csv` (filed alongside 8-K/8-K/A
before post-announcement PEAD entry cutoff t_post).

Outputs:
  - final_research/results/sec_ex991_cache.jsonl (resumable raw-extract cache)
  - final_research/results/sec_ex991_texts.csv   (clean 1,773-row aligned table)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import threading
import time
import zipfile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
EARN_DATA = ROOT / "EARN_FinData_Starter" / "data"
STEP26_MAP = ROOT / "EARN_FinData_Starter" / "outputs" / "step26" / "ticker_cik_map.csv"
EVENTS_CSV = ROOT / "final_research" / "results" / "earn_fusion_events_table.csv"
CACHE_JSONL = ROOT / "final_research" / "results" / "sec_ex991_cache.jsonl"
OUT_CSV = ROOT / "final_research" / "results" / "sec_ex991_texts.csv"

SEC_HEADERS = {
    "User-Agent": "EARN-Fusion-Research PrakharParihar prakhar.23mip10077@vitbhopal.ac.in",
    "Accept-Encoding": "gzip, deflate",
}
MIN_INTERVAL_SEC = 0.118  # Global limit: <= 8.5 req/sec across workers (SEC allows 10 req/sec)
MAX_DOC_BYTES = 262_144   # 256 KB cap skips multi-MB accounting tables while capturing lead prose


class _HTMLTextExtractor(HTMLParser):
    """Lightweight HTML text extractor skipping scripts, styles, and hidden XBRL headers."""

    SKIP_TAGS = {"script", "style", "head", "title"}
    BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "").lower() for k, v in attrs}
        if t in self.SKIP_TAGS or t.startswith("ix:header") or t.startswith("ix:hidden"):
            self._skip_depth += 1
            return
        if "display:none" in attr_map.get("style", "").replace(" ", ""):
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if (t in self.SKIP_TAGS or t.startswith("ix:header") or t.startswith("ix:hidden")) and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def clean_exhibit_text(raw_bytes: bytes) -> tuple[str, str]:
    """Extract clean readable press-release headline and narrative lead text."""
    html_str = raw_bytes.decode("utf-8", errors="ignore")
    parser = _HTMLTextExtractor()
    try:
        parser.feed(html_str)
        raw_text = parser.get_text()
    except Exception:
        raw_text = re.sub(r"<[^>]+>", " ", html_str)

    lines = []
    skip_pat = re.compile(
        r"^(exhibit\s*99(\.1)?|quicklinks|table of contents|press release|for immediate release|"
        r"united states|securities and exchange commission|washington,\s*d\.?c\.?|\d+)$",
        re.I,
    )
    for ln in raw_text.splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        if len(s) < 12:
            continue
        if skip_pat.match(s):
            continue
        alpha = sum(ch.isalpha() for ch in s)
        if alpha < 8 or alpha / max(len(s), 1) < 0.35:
            continue
        lines.append(s)
        if sum(len(x) for x in lines) >= 2200:
            break

    full = re.sub(r"\s+", " ", " ".join(lines)).strip()[:1800]
    headline = ""
    for s in lines[:5]:
        if 20 <= len(s) <= 220:
            headline = s
            break
    if not headline and full:
        headline = full[:180].rsplit(" ", 1)[0]
    return headline, full


class RateLimitedSECClient:
    """Thread-safe SEC EDGAR HTTP fetcher with connection pooling and global rate gate."""

    def __init__(self) -> None:
        self._gate_lock = threading.Lock()
        self._next_allowed = 0.0
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(SEC_HEADERS)
            self._local.session = sess
        return sess

    def _wait_turn(self) -> None:
        with self._gate_lock:
            now = time.monotonic()
            target = max(now, self._next_allowed)
            self._next_allowed = target + MIN_INTERVAL_SEC
        if target > now:
            time.sleep(target - now)

    def get(self, url: str, max_bytes: int | None = None, retries: int = 3) -> bytes:
        for attempt in range(retries):
            self._wait_turn()
            try:
                resp = self._session().get(url, timeout=15, stream=max_bytes is not None)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    resp.close()
                    if attempt < retries - 1:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                resp.raise_for_status()
                if max_bytes is None:
                    return resp.content
                chunks = []
                total = 0
                for chunk in resp.iter_content(chunk_size=16384):
                    if not chunk:
                        continue
                    chunks.append(chunk)
                    total += len(chunk)
                    if total >= max_bytes:
                        break
                resp.close()
                return b"".join(chunks)[:max_bytes]
            except Exception:
                if attempt < retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Failed GET {url}")


def pick_exhibit_doc(items: list[dict], primary_doc: str | None) -> tuple[str | None, str]:
    """Select the best press-release document from SEC filing index.json."""
    names = [str(it.get("name", "")) for it in items if it.get("name")]
    candidates = [
        n for n in names
        if n.lower().endswith((".htm", ".html", ".txt"))
        and "index" not in n.lower()
        and not re.match(r"^r\d+\.htm", n.lower())
    ]

    p1 = [n for n in candidates if re.search(r"(99[-_.]?0*1|ex[-_.]?991)", n, re.I)]
    if p1:
        return p1[0], "ex99_1"

    p2 = [n for n in candidates if re.search(r"(ex[-_.]?99|99[-_.]?ex|press|release|earn|q[1-4])", n, re.I)]
    if p2:
        return p2[0], "ex99_other"

    non_prim = [n for n in candidates if not primary_doc or n.lower() != str(primary_doc).lower()]
    if non_prim:
        return non_prim[0], "other_htm"

    if primary_doc:
        return str(primary_doc), "primary_8k"
    return None, "missing"


def build_event_accession_map(events_df: pd.DataFrame) -> pd.DataFrame:
    """Match all Track 2 events 1-to-1 to SEC CIK and accessionNumber from submissions.zip."""
    cik_df = pd.read_csv(STEP26_MAP, dtype={"cik": str})
    cik_to_sym = {str(r["cik"]).zfill(10): str(r["symbol"]).strip().upper() for _, r in cik_df.iterrows()}

    lookup: dict[tuple[str, str], tuple[str, str, str]] = {}
    with zipfile.ZipFile(EARN_DATA / "submissions.zip", "r") as zf:
        for fn in zf.namelist():
            if not (fn.startswith("CIK") and len(fn) >= 13 and fn[3:13] in cik_to_sym):
                continue
            cik = fn[3:13]
            sym = cik_to_sym[cik]
            obj = json.load(zf.open(fn))
            blk = obj["filings"]["recent"] if "filings" in obj and "recent" in obj["filings"] else obj
            forms = blk.get("form", [])
            items = blk.get("items", [])
            fdates = blk.get("filingDate", [])
            accns = blk.get("accessionNumber", [])
            pdocs = blk.get("primaryDocument", [None] * len(forms))
            for i, f in enumerate(forms):
                if f in {"8-K", "8-K/A"} and "2.02" in str(items[i]):
                    lookup.setdefault(
                        (sym, str(fdates[i])),
                        (cik, str(accns[i]), str(pdocs[i] or "")),
                    )

    rows = []
    for idx, r in events_df.iterrows():
        key = (str(r["symbol"]).strip().upper(), str(r["filing_date"]))
        cik, accn, pdoc = lookup[key]
        rows.append({
            "event_idx": int(idx),
            "symbol": r["symbol"],
            "filing_date": r["filing_date"],
            "split": r["split"],
            "cik_int": str(int(cik)),
            "accession_number": accn,
            "primary_doc": pdoc,
        })
    return pd.DataFrame(rows)


def _fetch_one(client: RateLimitedSECClient, row: dict) -> dict:
    ev_idx = int(row["event_idx"])
    cik_int = row["cik_int"]
    acc_nodash = str(row["accession_number"]).replace("-", "")
    base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}"
    rec = {
        "event_idx": ev_idx,
        "symbol": row["symbol"],
        "filing_date": row["filing_date"],
        "split": row["split"],
        "accession_number": row["accession_number"],
        "source_type": "missing",
        "doc_name": "",
        "ex991_headline": "",
        "ex991_text": "",
        "text_len": 0,
    }
    try:
        idx_bytes = client.get(f"{base_url}/index.json")
        idx_obj = json.loads(idx_bytes.decode("utf-8", errors="ignore"))
        doc_name, src_type = pick_exhibit_doc(
            idx_obj.get("directory", {}).get("item", []),
            row["primary_doc"],
        )
        if doc_name:
            doc_bytes = client.get(f"{base_url}/{doc_name}", max_bytes=MAX_DOC_BYTES)
            hl, txt = clean_exhibit_text(doc_bytes)
            if len(txt) >= 40:
                rec["source_type"] = src_type
                rec["doc_name"] = doc_name
                rec["ex991_headline"] = hl
                rec["ex991_text"] = txt
                rec["text_len"] = len(txt)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return rec


def main() -> None:
    events_df = pd.read_csv(EVENTS_CSV)
    meta_df = build_event_accession_map(events_df)

    cache: dict[int, dict] = {}
    if CACHE_JSONL.exists():
        for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cache[int(rec["event_idx"])] = rec

    pending_rows = meta_df[~meta_df["event_idx"].isin(cache.keys())].to_dict(orient="records")
    print(f"Total events: {len(meta_df)} | Cached: {len(cache)} | Remaining to fetch: {len(pending_rows)}", flush=True)

    client = RateLimitedSECClient()
    t0 = time.monotonic()
    fetched_ok = 0

    if pending_rows:
        with CACHE_JSONL.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_one, client, row) for row in pending_rows]
            for step_i, fut in enumerate(as_completed(futs), start=1):
                rec = fut.result()
                cache[int(rec["event_idx"])] = rec
                if rec.get("text_len", 0) >= 40:
                    fetched_ok += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if step_i % 100 == 0 or step_i == len(pending_rows):
                    fh.flush()
                    elapsed = time.monotonic() - t0
                    rate = step_i / max(elapsed, 0.1)
                    print(f"[{step_i}/{len(pending_rows)}] ok_this_run={fetched_ok} rate={rate:.2f} ev/s elapsed={elapsed:.1f}s", flush=True)

    out_rows = [cache[int(i)] for i in range(len(meta_df))]
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_CSV, index=False)
    cov = (out_df["text_len"] >= 40).mean()
    print(f"Saved {OUT_CSV} ({len(out_df)} rows) | Exhibit text coverage={cov*100:.2f}% | by source:\n{out_df['source_type'].value_counts()}", flush=True)


if __name__ == "__main__":
    main()
