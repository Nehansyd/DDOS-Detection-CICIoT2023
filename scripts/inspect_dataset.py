
from pathlib import Path
import pandas as pd

# Dataset location
DATA_DIR = Path("dataset/extracted")

# Find all CSV files recursively
csv_files = list(DATA_DIR.rglob("*.csv"))

print("=" * 70)
print("CICIoT2023 DATASET INSPECTION")
print("=" * 70)

print(f"\nTotal CSV files found: {len(csv_files)}")

if not csv_files:
    print("ERROR: No CSV files found. Check your extraction folder.")
    raise SystemExit

for i, file in enumerate(csv_files, start=1):

    print("\n" + "=" * 70)
    print(f"FILE {i}: {file.name}")
    print("=" * 70)

    print(f"File size: {file.stat().st_size / (1024**2):.2f} MB")

    try:
        # Read column names only
        header = pd.read_csv(file, nrows=0)
        columns = header.columns.tolist()

        print(f"\nNumber of columns: {len(columns)}")
        print("\nColumn names:")
        for col in columns:
            print(" -", col)

        # Read a small sample, not the complete dataset
        sample = pd.read_csv(file, nrows=10000, low_memory=False)

        # Find possible label columns
        label_columns = [
            col for col in sample.columns
            if "label" in col.lower()
        ]

        print("\nPossible label columns:", label_columns)

        for col in label_columns:
            print(f"\nSample label distribution for '{col}':")
            print(sample[col].value_counts().head(30))

    except Exception as e:
        print(f"ERROR reading file: {e}")

print("\n" + "=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)
