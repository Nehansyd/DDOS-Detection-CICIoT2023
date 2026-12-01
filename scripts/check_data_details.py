import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/extracted")

files = sorted(DATA_DIR.rglob("*.csv"))

print("=" * 65)
print("CICIoT2023 DATA DETAILS")
print("=" * 65)

total_rows = 0
benign_rows = 0
ddos_rows = 0

for file in files:
    try:
        df = pd.read_csv(file, low_memory=False)

        rows = len(df)
        total_rows += rows

        name = file.name.lower()

        if "benign" in name:
            category = "BENIGN"
            benign_rows += rows
        elif "ddos" in name:
            category = "DDOS"
            ddos_rows += rows
        else:
            category = "OTHER"

        print(
            f"{file.name} | "
            f"Rows: {rows:,} | "
            f"Columns: {len(df.columns)} | "
            f"Category: {category}"
        )

    except Exception as e:
        print(f"ERROR: {file.name} - {e}")

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

print(f"Total files: {len(files)}")
print(f"Total rows: {total_rows:,}")
print(f"Benign rows: {benign_rows:,}")
print(f"DDoS rows: {ddos_rows:,}")
print(f"Other attack rows: {total_rows - benign_rows - ddos_rows:,}")