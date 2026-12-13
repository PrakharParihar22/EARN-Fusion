
import json
import lzma
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
NEWS_DIR = ROOT / "data" / "historical_news"
OUT = ROOT / "outputs" / "step18"

OUT.mkdir(parents=True, exist_ok=True)

YEARS = [2017, 2018, 2019, 2020]
SAMPLE_LIMIT = 1000

def handle_nan(value):
    # Convert non-standard JSON NaN/Infinity to None
    return None

def short_value(value, limit=130):
    text = json.dumps(
        value,
        ensure_ascii=False,
        default=str
    )
    return text[:limit]

summary = []

print("\n=== STEP 18: JSON NEWS INSPECTION ===")

for year in YEARS:
    path = NEWS_DIR / f"{year}_processed.json.xz"

    print("\n" + "=" * 55)
    print("YEAR:", year)

    if not path.exists():
        print("ERROR: File not found")
        continue

    print(
        "Compressed size MB:",
        round(path.stat().st_size / (1024 ** 2), 2)
    )

    try:
        # Files are small enough for this initial inspection.
        with lzma.open(path, "rt", encoding="utf-8") as f:
            data = json.load(
                f,
                parse_constant=handle_nan
            )

        if isinstance(data, list):
            records = data[:SAMPLE_LIMIT]

        elif isinstance(data, dict):
            print("Top-level object keys:", list(data.keys()))

            # Inspect the first list-valued field, if present.
            list_fields = [
                k for k, v in data.items()
                if isinstance(v, list)
            ]

            if list_fields:
                key = list_fields[0]
                print("Record collection:", key)
                records = data[key][:SAMPLE_LIMIT]
            else:
                records = [data]

        else:
            raise ValueError(
                f"Unexpected top-level type: {type(data)}"
            )

        if not records:
            print("No records found")
            continue

        fields = Counter()

        for record in records:
            if isinstance(record, dict):
                fields.update(record.keys())

        print("Records sampled:", len(records))
        print("Fields:", list(fields.keys()))

        print("\n=== FIRST TWO RECORDS ===")

        for i, record in enumerate(records[:2], 1):
            print(f"\nRECORD {i}")

            if isinstance(record, dict):
                for key, value in record.items():
                    print(
                        f"{key}: {short_value(value)}"
                    )
            else:
                print(short_value(record))

        summary.append({
            "year": year,
            "status": "success",
            "sampled_records": len(records),
            "fields": list(fields.keys())
        })

    except Exception as exc:
        print("ERROR:", repr(exc))

        summary.append({
            "year": year,
            "status": "error",
            "error": str(exc)
        })

output = OUT / "news_schema_inspection.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL SUMMARY ===")

for item in summary:
    print(
        item["year"],
        "|",
        item["status"],
        "|",
        item.get("sampled_records", 0)
    )

print("\nSaved:", output)
print("Original compressed files remain unchanged.")
