import argparse
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "outputs" / "step19" / "news_relevance_development_49.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "step20"

ALIASES_LOWER = {
    "AAPL": ["apple inc", "apple", "iphone", "ipad", "mac", "airpods"],
    "AMZN": ["amazon.com", "amazon", "aws", "prime video", "whole foods"],
    "BA": ["boeing", "737 max", "dreamliner"],
    "BABA": ["alibaba", "ant group", "taobao", "tmall"],
    "BAC": ["bank of america", "bofa", "merrill lynch"],
    "BRK": ["berkshire hathaway", "berkshire"],
    "C": ["citigroup", "citibank", "citi"],
    "DIS": ["walt disney", "disney", "disney+", "espn"],
    "GE": ["general electric", "ge healthcare", "ge power", "ge aviation"],
    "GOOGL": ["alphabet", "google", "youtube", "waymo"],
    "GS": ["goldman sachs", "goldman"],
    "INTC": ["intel corporation", "intel corp", "intel"],
    "JPM": ["jpmorgan", "jp morgan", "j.p. morgan", "chase"],
    "KO": ["coca-cola", "coca cola", "coke"],
    "MA": ["mastercard"],
    "META": ["facebook", "meta platforms", "instagram", "whatsapp"],
    "MRNA": ["moderna"],
    "MSFT": ["microsoft", "azure", "xbox", "windows", "linkedin"],
    "MU": ["micron technology", "micron"],
    "NFLX": ["netflix"],
    "NVDA": ["nvidia", "geforce", "cuda"],
    "ORCL": ["oracle corporation", "oracle corp", "oracle"],
    "PFE": ["pfizer"],
    "QCOM": ["qualcomm", "snapdragon"],
    "T": ["at&t", "att", "warnermedia", "directv"],
    "TSLA": ["tesla inc", "tesla", "gigafactory", "supercharger"],
    "V": ["visa inc", "visa"],
    "VZ": ["verizon"],
    "WFC": ["wells fargo"],
    "WMT": ["walmart", "wal-mart"],
}

# Case-sensitive short tickers to prevent false hits on common lowercase words
ALIASES_CASE = {
    "BA": [r"\bBA\b"],
    "C": [r"\bC\b"],
    "GE": [r"\bGE\b", r"\bG\.E\.\b"],
    "GS": [r"\bGS\b"],
    "MA": [r"\bMA\b"],
    "MU": [r"\bMU\b"],
    "T": [r"\bT\b"],
    "V": [r"\bV\b"],
}

DIRECT_TERMS = [
    "earnings", "revenue", "profit", "loss", "guidance",
    "forecast", "sales", "quarterly results", "price target",
    "shares fell", "shares rose", "stock fell", "stock rose",
    "chief executive", "ceo", "acquisition", "acquire",
    "factory", "production", "deliveries", "product launch",
    "business", "restructuring", "cash flow", "dividend",
    "outlook", "financial results", "plant", "layoffs", "fraud", "sec"
]

INDIRECT_TERMS = [
    "competitor", "competition", "industry", "supply chain",
    "regulation", "regulatory", "market share", "chip shortage",
    "semiconductor", "trade restrictions", "antitrust",
    "sector", "industry demand", "market demand", "rival"
]

RELATED_MARKERS = [
    r"\brelated articles\b",
    r"\bmore from\b",
    r"\bmore:\s*$",
    r"\bread more:\s*",
    r"\bfurther reading\b",
]

ROUNDUP_PATTERNS = [
    r"\bdaily crunch\b",
    r"\bwhat to watch at\b",
    r"\bpicks and pans\b",
    r"\broundup\b",
    r"\bmarkets wrap\b",
]

AGGREGATOR_HEADERS = re.compile(r"^(?:TipRanks|Benzinga|Seeking Alpha)\b", re.I)

MACRO_SUBJECTS = [
    "s&p 500", "s&p", "dow", "nasdaq", "stock market", "equities",
    "market rally", "stocks", "wall street", "economy", "recession",
    "federal reserve", "fed ", "treasury", "yields", "inflation"
]

STOPWORDS = set("""
the a an and or but is are was were be been being to of in on at
for from by with as its it this that these those after before over
under into about than their they them he she his her we our you
your will would could should has have had not no do does did
""".split())


def clean(value):
    return "" if pd.isna(value) else str(value).strip()


def count_alias_matches(text, symbol):
    low = text.lower()
    total = 0
    found = []
    for term in ALIASES_LOWER.get(symbol, []):
        pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
        c = len(re.findall(pattern, low))
        if c:
            total += c
            found.append(term)
    for pat in ALIASES_CASE.get(symbol, []):
        c = len(re.findall(pat, text))
        if c:
            total += c
            found.append(pat)
    if symbol not in ALIASES_LOWER and symbol not in ALIASES_CASE:
        pat = r"\b" + re.escape(symbol) + r"\b"
        c = len(re.findall(pat, text))
        if c:
            total += c
            found.append(symbol)
    return total, found


def matches(text, terms):
    low = text.lower()
    found = []
    for term in terms:
        pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
        if re.search(pattern, low):
            found.append(term)
    return found


def core_body(text):
    positions = []
    for marker in RELATED_MARKERS:
        match = re.search(marker, text, flags=re.I | re.M)
        if match:
            positions.append(match.start())
    return text[:min(positions)] if positions else text


def headline_overlap(title, body, limit=3000):
    title_tokens = {
        t for t in re.findall(r"[a-z]{3,}", title.lower())
        if t not in STOPWORDS
    }
    body_tokens = {
        t for t in re.findall(r"[a-z]{3,}", body[:limit].lower())
        if t not in STOPWORDS
    }
    if not title_tokens:
        return 0.0
    return len(title_tokens & body_tokens) / len(title_tokens)


def is_competitor_or_secondary_in_title(title, symbol):
    low = title.lower()
    for term in ALIASES_LOWER.get(symbol, []):
        comp_pat = (
            r"(?:competition with|competing with|rival(?:s)? (?:to|with)|"
            r"challenger to|take(?:s|ing)? on|versus|vs\.?)\s+[^.]*\b"
            + re.escape(term) + r"\b"
        )
        if re.search(comp_pat, low):
            return True
        # e.g., "... over disagreements to focus on Tesla, SpaceX"
        sec_pat = r"(?:focus on|including|such as|like)\s+[^.]*\b" + re.escape(term) + r"\b"
        if re.search(sec_pat, low) and not low.startswith(term):
            return True
    return False


def is_macro_commentator_in_title(title, symbol):
    low = title.lower()
    for term in ALIASES_LOWER.get(symbol, []):
        m = re.search(
            r"(?<!\w)" + re.escape(term) +
            r"\s+(?:says|warns|sees|expects|predicts|forecasts|thinks|estimates|believes|notes)\b(.*)$",
            low,
        )
        if m and any(ms in m.group(1) for ms in MACRO_SUBJECTS):
            return True
    return False


def is_conference_appearance(title):
    return bool(re.search(
        r"\b(?:will discuss|to speak at|speaking at|panel at|keynote at|at tc sessions)\b",
        title.lower(),
    ))


def classify(row):
    symbol = str(row["symbol"]).upper().strip()
    title = clean(row.get("title", ""))
    body = clean(row.get("maintext", ""))

    if not title or not body:
        return "UNCERTAIN", "Missing title or article body", 0.0, 0.0

    ov3k = headline_overlap(title, body, 3000)
    ov450 = headline_overlap(title, body, 450)
    _, title_aliases = count_alias_matches(title, symbol)

    if ov3k < 0.20 or ov450 < 0.10:
        return (
            "UNCERTAIN",
            "Low headline/body lexical overlap; inspect article integrity",
            ov3k,
            ov450,
        )

    first_line = body.splitlines()[0].strip() if body.splitlines() else ""
    if AGGREGATOR_HEADERS.match(first_line) and not title_aliases and ov450 <= 0.25:
        return (
            "UNCERTAIN",
            "Aggregator lead headline mismatches article title",
            ov3k,
            ov450,
        )

    core = core_body(body)
    core_cnt, core_aliases = count_alias_matches(core, symbol)
    lead_cnt, _ = count_alias_matches(core[:500], symbol)
    body_cnt, _ = count_alias_matches(body, symbol)

    if not core_aliases and not title_aliases:
        if body_cnt > 0:
            return (
                "IRRELEVANT",
                "Company mention appears only in a likely related-content section",
                ov3k,
                ov450,
            )
        return "IRRELEVANT", "No company alias found in article core or headline", ov3k, ov450

    direct_hits = matches(core, DIRECT_TERMS)
    indirect_hits = matches(core, INDIRECT_TERMS)

    if title_aliases:
        if is_competitor_or_secondary_in_title(title, symbol):
            return "INDIRECT", "Company appears as secondary/competitor target in headline", ov3k, ov450
        if is_macro_commentator_in_title(title, symbol):
            return "INDIRECT", "Company cited as market/macro commentator in headline", ov3k, ov450
        if is_conference_appearance(title):
            return "INDIRECT", "Executive conference/panel appearance without corporate action", ov3k, ov450
        return "DIRECT", "Company alias in headline as primary subject", ov3k, ov450

    # Body-only mentions (company absent from headline)
    header_and_lead = (title + " " + core[:250]).lower()
    if any(re.search(p, header_and_lead) for p in ROUNDUP_PATTERNS):
        return "IRRELEVANT", "Multi-company roundup or newsletter digest", ov3k, ov450

    if lead_cnt >= 2 and core_cnt >= 4 and direct_hits:
        return (
            "DIRECT",
            "Company prominent in opening lead and core body with direct financial evidence",
            ov3k,
            ov450,
        )

    # Analyst/broker quote on another subject (e.g. bank analyst commenting on another stock)
    for term in ALIASES_LOWER.get(symbol, []):
        if re.search(
            r"(?<!\w)" + re.escape(term) + r"(?:\s+\([^)]+\)|.{0,30}\b(?:analyst|strategist|wrote|rating)\b)",
            core.lower(),
        ) and core_cnt <= 2:
            return "IRRELEVANT", "Company cited only as analyst/broker on another subject", ov3k, ov450

    if core_cnt == 1 and lead_cnt == 0:
        if indirect_hits and any(w in title.lower() for w in ["chip", "semiconductor", "tech", "supply", "pc", "ev", "streaming"]):
            return "INDIRECT", "Passing body mention in relevant industry context", ov3k, ov450
        return "IRRELEVANT", "Single passing body mention outside lead and headline", ov3k, ov450

    if indirect_hits or core_cnt >= 2:
        return "INDIRECT", "Company mentioned in body without primary headline focus", ov3k, ov450

    return "IRRELEVANT", "Incidental body mention without substantive relevance", ov3k, ov450


def run_filter(input_path: Path, output_path: Path, label: str = ""):
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input: {input_path}")

    df = pd.read_csv(input_path)
    required = {"symbol", "title", "maintext"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    results = df.apply(classify, axis=1, result_type="expand")
    results.columns = [
        "predicted_label",
        "prediction_reason",
        "headline_body_overlap",
        "headline_lead_overlap",
    ]
    output = pd.concat([df, results], axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    tag = f" ({label})" if label else ""
    print(f"\n===== RULE FILTER V2{tag} =====")
    print("Records:", len(output))
    print("\nPredicted labels:")
    print(output["predicted_label"].value_counts().to_string())

    if "relevance_label" in output.columns and output["relevance_label"].notna().any():
        labeled = output[output["relevance_label"].notna()].copy()
        print(f"\nManual vs predicted (n={len(labeled)}):")
        print(pd.crosstab(
            labeled["relevance_label"],
            labeled["predicted_label"],
            margins=True,
        ).to_string())
        acc = (labeled["relevance_label"] == labeled["predicted_label"]).mean()
        tp_dir = ((labeled["relevance_label"] == "DIRECT") & (labeled["predicted_label"] == "DIRECT")).sum()
        pred_dir = (labeled["predicted_label"] == "DIRECT").sum()
        true_dir = (labeled["relevance_label"] == "DIRECT").sum()
        prec = tp_dir / pred_dir if pred_dir else 0.0
        rec = tp_dir / true_dir if true_dir else 0.0
        print(f"Overall 4-class accuracy: {acc:.3f} | DIRECT precision: {prec:.3f} ({tp_dir}/{pred_dir}) | DIRECT recall: {rec:.3f} ({tp_dir}/{true_dir})")

    print("Saved:", output_path)
    return output


def main():
    parser = argparse.ArgumentParser(description="Company-level financial news relevance filter (v2).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "development_rule_filter_v2.csv")
    parser.add_argument("--run-all", action="store_true", help="Run on dev_49, holdout_21, and full master_1465.")
    args = parser.parse_args()

    if args.run_all:
        s36 = ROOT / "outputs" / "step19"
        s37 = ROOT / "outputs" / "step20"
        run_filter(s36 / "news_relevance_development_49.csv", s37 / "development_rule_filter_v2.csv", "DEV 49")
        run_filter(s36 / "news_relevance_holdout_21.csv", s37 / "holdout_rule_filter_v2.csv", "HOLDOUT 21")
        run_filter(s36 / "news_relevance_evaluation_master.csv", s37 / "master_rule_filter_v2.csv", "MASTER 1465")
    else:
        run_filter(args.input, args.output)


if __name__ == "__main__":
    main()
