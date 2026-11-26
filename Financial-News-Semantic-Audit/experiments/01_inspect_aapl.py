from pathlib import Path
import pandas as pd
import re
import sys


def numeric_iter(filename):
    match = re.search(r"headlinesIter(\d+)", filename)
    return int(match.group(1)) if match else 999999


if len(sys.argv) < 2:
    print("Usage:")
    print('python experiments/01_inspect_aapl.py "PATH_TO_AAPL_FOLDER"')
    sys.exit()

data_dir = Path(sys.argv[1])

if not data_dir.exists():
    print("Folder not found:", data_dir)
    sys.exit()


print("\n==============================")
print(" AAPL DATASET INSPECTION")
print("==============================\n")

# ------------------------------------
# 1. Find files
# ------------------------------------

headline_files = list(data_dir.glob("headlinesIter*.csv"))
headline_files = sorted(
    headline_files,
    key=lambda x: numeric_iter(x.name)
)

stock_files = list(data_dir.glob("stocks_ts_*.csv"))

polarity_file = data_dir / "textPolarity.csv"


print("Dataset folder:")
print(data_dir)

print("\nHeadline iteration files:", len(headline_files))

if headline_files:
    print("First:", headline_files[0].name)
    print("Last :", headline_files[-1].name)

print("\nStock files:", len(stock_files))

for f in stock_files:
    print(" -", f.name)

print("\ntextPolarity.csv exists:", polarity_file.exists())


# ------------------------------------
# Helper
# ------------------------------------

def inspect_csv(filepath, title):

    print("\n\n================================")
    print(title)
    print("================================")

    try:
        df = pd.read_csv(filepath)

        print("\nFile:")
        print(filepath.name)

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")
        print(list(df.columns))

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nDuplicate rows:")
        print(df.duplicated().sum())

        return df

    except Exception as e:

        print("ERROR reading file:")
        print(e)

        return None


# ------------------------------------
# 2. Inspect main stock file
# ------------------------------------

stock_df = None

if stock_files:

    stock_df = inspect_csv(
        stock_files[0],
        "MAIN STOCK TIME-SERIES FILE"
    )


# ------------------------------------
# 3. Inspect polarity file
# ------------------------------------

if polarity_file.exists():

    polarity_df = inspect_csv(
        polarity_file,
        "TEXT POLARITY FILE"
    )


# ------------------------------------
# 4. Inspect sample headline files
# ------------------------------------

if headline_files:

    sample_indices = [
        0,
        len(headline_files) // 2,
        len(headline_files) - 1
    ]

    for i in sample_indices:

        inspect_csv(
            headline_files[i],
            f"HEADLINE SAMPLE: {headline_files[i].name}"
        )


# ------------------------------------
# 5. Count rows in all headline files
# ------------------------------------

print("\n\n================================")
print("HEADLINE FILE SUMMARY")
print("================================")

total_rows = 0
successful = 0
failed = 0

for file in headline_files:

    try:

        df = pd.read_csv(file)

        total_rows += len(df)
        successful += 1

    except Exception:

        failed += 1


print("Files successfully read :", successful)
print("Files failed            :", failed)
print("Total rows across files :", total_rows)


# ------------------------------------
# 6. Basic stock information
# ------------------------------------

if stock_df is not None:

    print("\n\n================================")
    print("STOCK DATA SUMMARY")
    print("================================")

    print("Rows:", len(stock_df))
    print("Columns:", len(stock_df.columns))

    # Try finding a date column automatically

    possible_date_columns = [
        col for col in stock_df.columns
        if "date" in col.lower()
    ]

    print("\nPossible date columns:")
    print(possible_date_columns)

    if possible_date_columns:

        date_col = possible_date_columns[0]

        dates = pd.to_datetime(
            stock_df[date_col],
            errors="coerce"
        )

        print("\nEarliest date:")
        print(dates.min())

        print("\nLatest date:")
        print(dates.max())


print("\n==============================")
print("INSPECTION COMPLETE")
print("==============================")