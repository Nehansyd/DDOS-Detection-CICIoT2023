
from pathlib import Path
import csv
import pandas as pd
import time

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "extracted" / "CSV"
BENIGN_DIR_NAME = "Benign_Final"

OUTPUT_DIR = ROOT / "results" / "split_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("CICIoT2023 ATTACK SOURCE-FILE AUDIT")
print("=" * 75)

start_time = time.time()

# =====================================================
# STEP 1: FIND ALL ATTACK CSV FILES
# =====================================================

files = sorted(
    file for file in DATA_DIR.rglob("*.csv")
    if file.parent.name != BENIGN_DIR_NAME
)

print(f"\nAttack source files found: {len(files)}")

if not files:
    raise FileNotFoundError("No attack CSV files found.")

# =====================================================
# STEP 2: COUNT RECORDS IN EACH SOURCE FILE
# =====================================================

file_results = []

for index, file in enumerate(files, start=1):

    print(f"[{index}/{len(files)}] Inspecting {file.parent.name}/{file.name}")

    with open(
        file,
        "r",
        encoding="utf-8",
        errors="replace",
        newline=""
    ) as f:

        row_count = sum(1 for _ in csv.reader(f)) - 1

    file_results.append({
        "Attack_Category": file.parent.name,
        "Source_File": file.name,
        "Relative_Path": file.relative_to(DATA_DIR).as_posix(),
        "Records": row_count,
        "Size_MB": round(file.stat().st_size / (1024 * 1024), 2)
    })

# =====================================================
# STEP 3: SAVE FILE-LEVEL REPORT
# =====================================================

file_df = pd.DataFrame(file_results)

file_report = OUTPUT_DIR / "attack_source_file_audit.csv"

file_df.to_csv(file_report, index=False)

print("\nFILE-LEVEL AUDIT")
print(file_df.to_string(index=False))

# =====================================================
# STEP 4: CATEGORY-LEVEL SUMMARY
# =====================================================

category_df = (
    file_df.groupby("Attack_Category")
    .agg(
        Source_Files=("Source_File", "count"),
        Total_Records=("Records", "sum"),
        Total_Size_MB=("Size_MB", "sum")
    )
    .reset_index()
    .sort_values("Total_Records", ascending=False)
)

category_report = OUTPUT_DIR / "attack_category_summary.csv"

category_df.to_csv(category_report, index=False)

print("\n" + "=" * 75)
print("ATTACK CATEGORY SUMMARY")
print("=" * 75)

print(category_df.to_string(index=False))

# =====================================================
# STEP 5: TOTALS
# =====================================================

print("\n" + "=" * 75)
print("AUDIT TOTALS")
print("=" * 75)

print("Attack source files:", len(file_df))
print("Attack categories:", file_df["Attack_Category"].nunique())

print(
    "Total attack records:",
    f"{file_df['Records'].sum():,}"
)

print(
    "Total attack size (MB):",
    round(file_df["Size_MB"].sum(), 2)
)

print("\nReports saved:")
print(file_report)
print(category_report)

print(f"\nElapsed time: {time.time() - start_time:.2f} seconds")

print("\nATTACK SOURCE AUDIT COMPLETED")
print("=" * 75)
