from pathlib import Path
import csv
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

BENIGN_DIR = ROOT / "dataset" / "extracted" / "CSV" / "Benign_Final"

SPLIT_DIR = ROOT / "dataset" / "processed" / "stage3"

print("=" * 70)
print("BENIGN SOURCE FILE AUDIT")
print("=" * 70)

# -------------------------------------------------
# 1. Inspect original benign CSV files
# -------------------------------------------------

files = sorted(BENIGN_DIR.rglob("*.csv"))

results = []

for file in files:

    print(f"\nInspecting: {file.name}")

    with open(file, "r", encoding="utf-8", errors="replace", newline="") as f:
        row_count = sum(1 for _ in csv.reader(f)) - 1

    results.append({
        "File": file.name,
        "Records": row_count,
        "Size_MB": round(file.stat().st_size / (1024 * 1024), 2)
    })

source_df = pd.DataFrame(results)

print("\nORIGINAL BENIGN FILES")
print(source_df.to_string(index=False))

print("\nTotal benign records:", f"{source_df['Records'].sum():,}")

# -------------------------------------------------
# 2. Inspect how source files were assigned
# -------------------------------------------------

print("\n" + "=" * 70)
print("CURRENT TRAIN / VALIDATION / TEST SPLIT")
print("=" * 70)

for split in ["train", "validation", "test"]:

    path = SPLIT_DIR / f"{split}.parquet"

    df = pd.read_parquet(
        path,
        columns=["Source_File", "Label"]
    )

    benign = df[df["Label"] == 0]

    print(f"\n{split.upper()}")

    print("Benign records:", f"{len(benign):,}")

    print("\nSource-file distribution:")

    print(
        benign.groupby("Source_File")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )

    del df, benign

print("\nAUDIT COMPLETED")