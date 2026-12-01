
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import json

# ============================================================
# EXPERIMENT A: DATASET VERIFICATION
# Source-file-based unseen PCAP capture evaluation
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "processed" / "stage3"
OUTPUT_DIR = ROOT / "results" / "experiment_A"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 500_000

EXPECTED = {
    "train": 605_998,
    "validation": 23_051_771,
    "test": 23_118_931
}

print("=" * 70)
print("EXPERIMENT A - DATASET VERIFICATION")
print("=" * 70)

# ============================================================
# STEP 1: VERIFY FILE EXISTENCE
# ============================================================

for split in ["train", "validation", "test"]:

    path = DATA_DIR / f"{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {path}"
        )

print("\nAll three Parquet files found.")

# ============================================================
# STEP 2: INSPECT EACH SPLIT
# ============================================================

all_sources = {}
summary = []

for split in ["train", "validation", "test"]:

    path = DATA_DIR / f"{split}.parquet"

    print("\n" + "-" * 60)
    print(f"CHECKING {split.upper()}")
    print("-" * 60)

    parquet = pq.ParquetFile(path)

    rows = 0
    benign = 0
    attacks = 0

    source_counts = {}

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[
            "Source_File",
            "Label",
            "Attack_Category"
        ]
    ):

        df = batch.to_pandas()

        rows += len(df)

        benign += int(
            (df["Label"] == 0).sum()
        )

        attacks += int(
            (df["Label"] == 1).sum()
        )

        counts = df["Source_File"].value_counts()

        for source, count in counts.items():

            source_counts[source] = (
                source_counts.get(source, 0) + int(count)
            )

        del df

    all_sources[split] = source_counts

    record_match = bool(rows == EXPECTED[split])

    summary.append({
        "Split": split,
        "Total_Records": rows,
        "Benign_Records": benign,
        "Attack_Records": attacks,
        "Source_Files": len(source_counts),
        "Expected_Records": EXPECTED[split],
        "Record_Count_Match": record_match
    })

    print(f"Total records: {rows:,}")
    print(f"Benign records: {benign:,}")
    print(f"Attack records: {attacks:,}")
    print(f"Source files: {len(source_counts)}")
    print(f"Record count matches: {record_match}")

# ============================================================
# STEP 3: CHECK SOURCE-FILE OVERLAP
# ============================================================

print("\n" + "=" * 70)
print("SOURCE-FILE SEPARATION CHECK")
print("=" * 70)

source_sets = {
    split: set(values.keys())
    for split, values in all_sources.items()
}

train_val_overlap = (
    source_sets["train"] & source_sets["validation"]
)

train_test_overlap = (
    source_sets["train"] & source_sets["test"]
)

val_test_overlap = (
    source_sets["validation"] & source_sets["test"]
)

overlap = (
    train_val_overlap
    | train_test_overlap
    | val_test_overlap
)

all_unique_sources = set.union(*source_sets.values())

print(
    "Training-validation overlap:",
    len(train_val_overlap)
)

print(
    "Training-testing overlap:",
    len(train_test_overlap)
)

print(
    "Validation-testing overlap:",
    len(val_test_overlap)
)

print(
    "Total unique source files:",
    len(all_unique_sources)
)

print(
    "Total overlapping source files:",
    len(overlap)
)

# ============================================================
# STEP 4: CREATE SOURCE ASSIGNMENT REPORT
# ============================================================

assignments = []

for source in sorted(all_unique_sources):

    assigned_splits = [
        split
        for split in ["train", "validation", "test"]
        if source in all_sources[split]
    ]

    assignments.append({
        "Source_File": source,
        "Assigned_Splits": ", ".join(assigned_splits),
        "Number_of_Splits": len(assigned_splits),
        "No_Leakage": bool(len(assigned_splits) == 1)
    })

assignment_df = pd.DataFrame(assignments)

assignment_df.to_csv(
    OUTPUT_DIR / "source_assignment_verification.csv",
    index=False
)

# ============================================================
# STEP 5: CREATE SPLIT SUMMARY
# ============================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "experiment_A_verification.csv",
    index=False
)

# ============================================================
# STEP 6: FINAL VERIFICATION SUMMARY
# ============================================================

total_records = int(
    summary_df["Total_Records"].sum()
)

total_benign = int(
    summary_df["Benign_Records"].sum()
)

total_attacks = int(
    summary_df["Attack_Records"].sum()
)

all_counts_match = bool(
    summary_df["Record_Count_Match"].all()
)

training_only_benign = bool(
    summary_df.loc[
        summary_df["Split"] == "train",
        "Attack_Records"
    ].iloc[0] == 0
)

source_separation_passed = bool(
    len(overlap) == 0
)

# Check the complete expected total.
complete_dataset_preserved = bool(
    total_records == 46_776_700
)

result = {
    "Total_Records": total_records,
    "Total_Benign_Records": total_benign,
    "Total_Attack_Records": total_attacks,
    "Unique_Source_Files": int(len(all_unique_sources)),
    "Source_File_Overlap": int(len(overlap)),
    "Training_Contains_Only_Benign": training_only_benign,
    "All_Record_Counts_Match": all_counts_match,
    "Complete_Dataset_Preserved": complete_dataset_preserved,
    "Source_File_Separation_Passed": source_separation_passed
}

# ============================================================
# STEP 7: SAVE JSON REPORT
# ============================================================

json_path = OUTPUT_DIR / "verification_summary.json"

with open(json_path, "w", encoding="utf-8") as f:

    json.dump(
        result,
        f,
        indent=4
    )

# ============================================================
# STEP 8: DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT A - FINAL VERIFICATION RESULTS")
print("=" * 70)

for key, value in result.items():

    print(f"{key}: {value}")

print("\n" + "=" * 70)
print("VERIFICATION REPORTS SAVED")
print("=" * 70)

print(
    "Split summary:",
    OUTPUT_DIR / "experiment_A_verification.csv"
)

print(
    "Source assignment:",
    OUTPUT_DIR / "source_assignment_verification.csv"
)

print(
    "JSON summary:",
    json_path
)

print("\nEXPERIMENT A VERIFICATION COMPLETED")
print("=" * 70)
