
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "dataset" / "processed" / "stage3"
OUTPUT_DIR = ROOT / "results" / "split_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 500_000

all_results = []

for split in ["train", "validation", "test"]:

    path = SPLIT_DIR / f"{split}.parquet"
    parquet = pq.ParquetFile(path)

    print(f"\nAuditing {split.upper()}...")

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["Attack_Category", "Source_File", "Label"]
    ):

        df = batch.to_pandas()

        # Only attack records
        df = df[df["Label"] == 1]

        grouped = (
            df.groupby(["Attack_Category", "Source_File"])
            .size()
            .reset_index(name="Records")
        )

        grouped["Split"] = split
        all_results.append(grouped)

        del df

# Combine results
result = pd.concat(all_results, ignore_index=True)

# File-level assignment report
file_report = (
    result.groupby(
        ["Attack_Category", "Source_File", "Split"]
    )["Records"]
    .sum()
    .reset_index()
)

file_report.to_csv(
    OUTPUT_DIR / "current_attack_split_assignment.csv",
    index=False
)

# Category-level split coverage
coverage = (
    file_report.groupby(["Attack_Category", "Split"])
    .agg(
        Source_Files=("Source_File", "nunique"),
        Records=("Records", "sum")
    )
    .reset_index()
)

coverage.to_csv(
    OUTPUT_DIR / "current_attack_category_coverage.csv",
    index=False
)

# Count categories present in each split
category_presence = (
    coverage.groupby("Attack_Category")["Split"]
    .nunique()
)

print("\nATTACK CATEGORY COVERAGE")
print("Categories in both validation and test:",
      int((category_presence == 2).sum()))

print("Categories in only one split:",
      int((category_presence == 1).sum()))

print("\nCATEGORY SUMMARY")
print(coverage.to_string(index=False))

print("\nReports saved in:", OUTPUT_DIR)
print("AUDIT COMPLETED")
