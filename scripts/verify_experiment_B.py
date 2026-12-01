
from pathlib import Path
from collections import Counter
import json

import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "consolidated_dataset.parquet"
)

DATA_DIR = (
    PROJECT_DIR
    / "dataset"
    / "experiment_B"
    / "raw"
)

REPORT_DIR = PROJECT_DIR / "results" / "experiment_B_verification"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": DATA_DIR / "train.parquet",
    "validation": DATA_DIR / "validation.parquet",
    "test": DATA_DIR / "test.parquet",
}

BATCH_SIZE = 100_000

LABEL_COL = "Label"
CATEGORY_COL = "Attack_Category"
SOURCE_COL = "Source_File"


# ============================================================
# 2. CHECK FILES
# ============================================================

for path in [INPUT_FILE, *SPLITS.values()]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

expected_total = pq.ParquetFile(INPUT_FILE).metadata.num_rows

print("=" * 70)
print("EXPERIMENT B - DETAILED VERIFICATION")
print("=" * 70)

print(f"Original records: {expected_total:,}")


# ============================================================
# 3. COLLECT COUNTS FROM EACH SPLIT
# ============================================================

split_label_counts = Counter()
category_counts = Counter()
source_counts = Counter()
group_counts = Counter()

split_totals = {}
source_sets = {}

for split_name, file_path in SPLITS.items():

    print(f"\nReading {split_name}: {file_path}")

    parquet_file = pq.ParquetFile(file_path)

    total = 0
    sources = set()

    for batch in parquet_file.iter_batches(
        columns=[LABEL_COL, CATEGORY_COL, SOURCE_COL],
        batch_size=BATCH_SIZE,
    ):

        df = batch.to_pandas()
        total += len(df)

        if df[
            [LABEL_COL, CATEGORY_COL, SOURCE_COL]
        ].isnull().any().any():
            raise ValueError(
                f"Missing metadata found in {split_name}."
            )

        # Label counts
        for label, count in df[LABEL_COL].value_counts().items():
            split_label_counts[
                (split_name, int(label))
            ] += int(count)

        # Category counts
        grouped_categories = df.groupby(
            [LABEL_COL, CATEGORY_COL],
            sort=False,
        ).size()

        for (label, category), count in grouped_categories.items():
            category_counts[
                (split_name, int(label), str(category))
            ] += int(count)

        # Source-file counts
        grouped_sources = df.groupby(
            SOURCE_COL,
            sort=False,
        ).size()

        for source, count in grouped_sources.items():
            source = str(source)
            sources.add(source)

            source_counts[
                (split_name, source)
            ] += int(count)

        # Category and source group counts
        grouped = df.groupby(
            [LABEL_COL, CATEGORY_COL, SOURCE_COL],
            sort=False,
        ).size()

        for (label, category, source), count in grouped.items():
            group_counts[
                (
                    split_name,
                    int(label),
                    str(category),
                    str(source),
                )
            ] += int(count)

    split_totals[split_name] = total
    source_sets[split_name] = sources

    print(f"Records: {total:,}")
    print(f"Unique source files: {len(sources)}")


# ============================================================
# 4. BENIGN AND ATTACK RATIOS
# ============================================================

rows = []

for split_name in SPLITS:

    benign = split_label_counts[(split_name, 0)]
    attack = split_label_counts[(split_name, 1)]
    total = benign + attack

    rows.append({
        "Split": split_name,
        "Total_Records": total,
        "Benign_Records": benign,
        "Attack_Records": attack,
        "Benign_Percentage": (
            benign / total * 100 if total else 0
        ),
        "Attack_Percentage": (
            attack / total * 100 if total else 0
        ),
    })

split_summary = pd.DataFrame(rows)

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

print(split_summary.to_string(index=False))

split_summary.to_csv(
    REPORT_DIR / "label_distribution.csv",
    index=False,
)


# ============================================================
# 5. CHECK BENIGN 70:15:15
# ============================================================

total_benign = sum(
    split_label_counts[(split_name, 0)]
    for split_name in SPLITS
)

benign_ratios = {}

for split_name in SPLITS:

    count = split_label_counts[(split_name, 0)]

    benign_ratios[split_name] = (
        count / total_benign * 100
        if total_benign else 0
    )

print("\n" + "=" * 70)
print("BENIGN SPLIT RATIOS")
print("=" * 70)

for split_name, percentage in benign_ratios.items():
    print(f"{split_name.title():12s}: {percentage:.4f}%")

benign_targets = {
    "train": 70.0,
    "validation": 15.0,
    "test": 15.0,
}


# ============================================================
# 6. CHECK ATTACK 50:50
# ============================================================

total_attack = sum(
    split_label_counts[(split_name, 1)]
    for split_name in SPLITS
)

attack_ratios = {}

for split_name in SPLITS:

    count = split_label_counts[(split_name, 1)]

    attack_ratios[split_name] = (
        count / total_attack * 100
        if total_attack else 0
    )

print("\n" + "=" * 70)
print("ATTACK SPLIT RATIOS")
print("=" * 70)

for split_name, percentage in attack_ratios.items():
    print(f"{split_name.title():12s}: {percentage:.4f}%")

attack_targets = {
    "train": 0.0,
    "validation": 50.0,
    "test": 50.0,
}


# ============================================================
# 7. CATEGORY-WISE DISTRIBUTION
# ============================================================

category_rows = []

for (split_name, label, category), count in category_counts.items():

    category_rows.append({
        "Split": split_name,
        "Label": label,
        "Attack_Category": category,
        "Records": count,
    })

category_df = pd.DataFrame(category_rows)

category_df.to_csv(
    REPORT_DIR / "category_distribution.csv",
    index=False,
)

attack_categories = set(
    category_df.loc[
        category_df["Label"] == 1,
        "Attack_Category",
    ]
)

print("\n" + "=" * 70)
print("ATTACK CATEGORY COVERAGE")
print("=" * 70)

for category in sorted(attack_categories):

    validation_count = category_counts[
        ("validation", 1, category)
    ]

    test_count = category_counts[
        ("test", 1, category)
    ]

    print(
        f"{category:35s} "
        f"Validation: {validation_count:>12,} "
        f"Test: {test_count:>12,}"
    )


# ============================================================
# 8. SOURCE-FILE DISTRIBUTION
# ============================================================

source_rows = []

all_sources = set().union(*source_sets.values())

for source in sorted(all_sources):

    row = {"Source_File": source}

    for split_name in SPLITS:
        row[split_name.title()] = source_counts[
            (split_name, source)
        ]

    row["Number_of_Splits"] = sum(
        source in source_sets[split_name]
        for split_name in SPLITS
    )

    source_rows.append(row)

source_df = pd.DataFrame(source_rows)

source_df.to_csv(
    REPORT_DIR / "source_distribution.csv",
    index=False,
)


# ============================================================
# 9. CATEGORY + SOURCE GROUP RATIO AUDIT
# ============================================================

group_rows = []

group_keys = {
    (label, category, source)
    for _, label, category, source in group_counts
}

for label, category, source in sorted(group_keys):

    train = group_counts[
        ("train", label, category, source)
    ]

    validation = group_counts[
        ("validation", label, category, source)
    ]

    test = group_counts[
        ("test", label, category, source)
    ]

    total = train + validation + test

    group_rows.append({
        "Label": label,
        "Attack_Category": category,
        "Source_File": source,
        "Train": train,
        "Validation": validation,
        "Test": test,
        "Total": total,
        "Train_Percentage": train / total * 100,
        "Validation_Percentage": validation / total * 100,
        "Test_Percentage": test / total * 100,
    })

group_df = pd.DataFrame(group_rows)

group_df.to_csv(
    REPORT_DIR / "category_source_ratio_audit.csv",
    index=False,
)


# ============================================================
# 10. FINAL CHECKS
# ============================================================

output_total = sum(split_totals.values())

train_attack = split_label_counts[("train", 1)]

checks = {
    "All_Records_Preserved": output_total == expected_total,
    "Training_Contains_Only_Benign": train_attack == 0,
    "All_33_Attack_Categories_Found": len(attack_categories) == 33,
    "All_309_Source_Files_Found": len(all_sources) == 309,
    "All_Splits_Non_Empty": all(
        split_totals[name] > 0 for name in SPLITS
    ),
}

# Check global ratios with a tolerance of 0.25 percentage points.
for split_name, target in benign_targets.items():

    actual = benign_ratios[split_name]

    checks[
        f"Benign_{split_name}_within_0.25_percentage_points"
    ] = abs(actual - target) <= 0.25

for split_name, target in attack_targets.items():

    actual = attack_ratios[split_name]

    checks[
        f"Attack_{split_name}_within_0.25_percentage_points"
    ] = abs(actual - target) <= 0.25

# Verify the source files are represented in the audit.
checks["Source_Audit_Contains_All_Sources"] = (
    len(source_df) == 309
)

summary = {
    "Experiment": "Experiment B",
    "Expected_Records": expected_total,
    "Output_Records": output_total,
    "Split_Record_Counts": split_totals,
    "Benign_Ratios_Percent": benign_ratios,
    "Attack_Ratios_Percent": attack_ratios,
    "Attack_Category_Count": len(attack_categories),
    "Source_File_Count": len(all_sources),
    "Checks": checks,
    "All_Checks_Passed": all(checks.values()),
    "Note": (
        "Source-file overlap is intentional in Experiment B. "
        "This script checks counts and distributions, not "
        "row-by-row content identity."
    ),
}

summary_path = REPORT_DIR / "experiment_B_detailed_verification.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL VERIFICATION")
print("=" * 70)

for name, passed in checks.items():
    print(f"{name:55s}: {'PASS' if passed else 'CHECK'}")

print("\nAll checks passed:", all(checks.values()))
print("\nReports saved in:")
print(REPORT_DIR)

print("\nVerification completed.")
