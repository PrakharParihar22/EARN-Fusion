import pandas as pd
from pathlib import Path

root = Path("outputs/step20")
out_dir = Path("outputs/step21")
out_dir.mkdir(parents=True, exist_ok=True)
source = root / "development_rule_filter_v1.csv"

df = pd.read_csv(source)

errors = df[
    (df["predicted_label"] == "DIRECT") &
    (df["relevance_label"] != "DIRECT")
].copy()

columns = [
    "symbol",
    "title",
    "relevance_label",
    "predicted_label",
    "prediction_reason",
    "headline_body_overlap",
    "maintext"
]

columns = [c for c in columns if c in errors.columns]

errors[columns].to_csv(
    out_dir / "step21_v1_direct_false_positives.csv",
    index=False
)

print("FALSE POSITIVES:", len(errors))
print("\nMANUAL LABEL DISTRIBUTION:")
print(errors["relevance_label"].value_counts().to_string())

print("\nFALSE POSITIVE ARTICLES:")
for _, row in errors.iterrows():
    print("\n" + "=" * 90)
    print("COMPANY:", row["symbol"])
    print("MANUAL:", row["relevance_label"])
    print("TITLE:", row["title"])
    print("REASON:", row["prediction_reason"])
    print("BODY:", str(row["maintext"])[:700])

print("\nSaved:", out_dir / "step21_v1_direct_false_positives.csv")
