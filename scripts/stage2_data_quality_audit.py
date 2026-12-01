
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from collections import defaultdict
import json
import time

# ============================================================
# STAGE 2: COMPLETE DATA QUALITY AUDIT
# Reads the complete Parquet dataset in chunks.
# Does NOT modify, delete, impute, or scale any data.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "dataset" / "processed" / "consolidated_dataset.parquet"
RESULT_DIR = PROJECT_DIR / "results" / "stage2_quality_audit"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100_000

FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number",
    "psh_flag_number", "ack_flag_number", "ece_flag_number",
    "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP",
    "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP",
    "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG",
    "Std", "Tot size", "IAT", "Number", "Variance"
]

METADATA = ["Attack_Category", "Label", "Source_File"]

print("=" * 70)
print("CICIoT2023 - STAGE 2 DATA QUALITY AUDIT")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

parquet_file = pq.ParquetFile(INPUT_FILE)

total_rows_expected = parquet_file.metadata.num_rows
columns = parquet_file.schema.names

print(f"\nInput file: {INPUT_FILE}")
print(f"Expected rows: {total_rows_expected:,}")
print(f"Columns: {len(columns)}")

missing_columns = [
    col for col in FEATURES + METADATA if col not in columns
]

if missing_columns:
    raise ValueError(f"Missing expected columns: {missing_columns}")

# ------------------------------------------------------------
# 1. INITIALIZE COUNTERS
# ------------------------------------------------------------

feature_stats = {
    feature: {
        "missing": 0,
        "positive_infinity": 0,
        "negative_infinity": 0,
        "finite_count": 0,
        "min": np.inf,
        "max": -np.inf,
        "sum": 0.0,
        "sum_squares": 0.0,
        "zero_count": 0,
        "negative_count": 0
    }
    for feature in FEATURES
}

category_stats = defaultdict(lambda: {
    "records": 0,
    "missing_feature_cells": 0,
    "infinite_feature_cells": 0,
    "duplicate_rows_within_batches": 0,
    "benign_records": 0,
    "attack_records": 0
})

label_counts = defaultdict(int)

total_rows = 0
missing_metadata = defaultdict(int)

# Duplicate definition:
# Exact duplicates across the 39 numerical features,
# Attack_Category and Label.
# Source_File is intentionally excluded.
#
# IMPORTANT:
# This script checks duplicates WITHIN each 100,000-row batch.
# It does not claim to count duplicates across different batches.

duplicate_columns = FEATURES + ["Attack_Category", "Label"]

duplicate_rows_within_batches = 0
batch_number = 0

start_time = time.time()

# ------------------------------------------------------------
# 2. READ THE ENTIRE DATASET IN BATCHES
# ------------------------------------------------------------

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=FEATURES + METADATA
):

    batch_number += 1
    df = batch.to_pandas()

    rows = len(df)
    total_rows += rows

    # --------------------------------------------------------
    # 3. FEATURE-LEVEL QUALITY
    # --------------------------------------------------------

    for feature in FEATURES:

        values = pd.to_numeric(df[feature], errors="coerce")
        array = values.to_numpy(dtype=np.float64)

        missing_mask = np.isnan(array)
        positive_inf_mask = np.isposinf(array)
        negative_inf_mask = np.isneginf(array)
        finite_mask = np.isfinite(array)

        stats = feature_stats[feature]

        stats["missing"] += int(missing_mask.sum())
        stats["positive_infinity"] += int(positive_inf_mask.sum())
        stats["negative_infinity"] += int(negative_inf_mask.sum())

        finite_values = array[finite_mask]

        if len(finite_values) > 0:

            stats["finite_count"] += len(finite_values)

            stats["min"] = min(
                stats["min"],
                float(finite_values.min())
            )

            stats["max"] = max(
                stats["max"],
                float(finite_values.max())
            )

            stats["sum"] += float(finite_values.sum(dtype=np.float64))

            stats["sum_squares"] += float(
                np.square(finite_values).sum(dtype=np.float64)
            )

            stats["zero_count"] += int((finite_values == 0).sum())
            stats["negative_count"] += int((finite_values < 0).sum())

    # --------------------------------------------------------
    # 4. CATEGORY-LEVEL QUALITY
    # --------------------------------------------------------

    for category, group in df.groupby("Attack_Category", sort=False):

        stats = category_stats[str(category)]

        stats["records"] += len(group)

        labels = group["Label"]

        stats["benign_records"] += int((labels == 0).sum())
        stats["attack_records"] += int((labels == 1).sum())

        missing_cells = int(group[FEATURES].isna().sum().sum())

        numeric = group[FEATURES].to_numpy(dtype=np.float64)

        infinite_cells = int(np.isinf(numeric).sum())

        stats["missing_feature_cells"] += missing_cells
        stats["infinite_feature_cells"] += infinite_cells

    # --------------------------------------------------------
    # 5. METADATA QUALITY
    # --------------------------------------------------------

    for column in METADATA:

        missing_metadata[column] += int(df[column].isna().sum())

    for label, count in df["Label"].value_counts(dropna=False).items():
        label_counts[str(label)] += int(count)

    # --------------------------------------------------------
    # 6. DUPLICATE CHECK WITHIN THIS BATCH
    # --------------------------------------------------------

    duplicate_mask = df.duplicated(
        subset=duplicate_columns,
        keep="first"
    )

    batch_duplicates = int(duplicate_mask.sum())

    duplicate_rows_within_batches += batch_duplicates

    # Attribute duplicate counts to their categories.
    if batch_duplicates > 0:

        duplicate_categories = (
            df.loc[duplicate_mask, "Attack_Category"]
            .value_counts()
        )

        for category, count in duplicate_categories.items():

            category_stats[str(category)][
                "duplicate_rows_within_batches"
            ] += int(count)

    # --------------------------------------------------------
    # 7. PROGRESS
    # --------------------------------------------------------

    print(
        f"Batch {batch_number:,} | "
        f"Rows processed: {total_rows:,} / {total_rows_expected:,} | "
        f"Batch duplicates: {batch_duplicates:,}"
    )

# ============================================================
# 8. GENERATE FEATURE QUALITY REPORT
# ============================================================

feature_rows = []

for feature, stats in feature_stats.items():

    finite_count = stats["finite_count"]

    if finite_count > 0:

        mean_value = stats["sum"] / finite_count

        variance = max(
            0.0,
            stats["sum_squares"] / finite_count - mean_value ** 2
        )

        std_value = np.sqrt(variance)

        minimum = stats["min"]
        maximum = stats["max"]

    else:

        mean_value = np.nan
        std_value = np.nan
        minimum = np.nan
        maximum = np.nan

    feature_rows.append({
        "Feature": feature,
        "Missing_Count": stats["missing"],
        "Positive_Infinity_Count": stats["positive_infinity"],
        "Negative_Infinity_Count": stats["negative_infinity"],
        "Finite_Count": finite_count,
        "Zero_Count": stats["zero_count"],
        "Negative_Value_Count": stats["negative_count"],
        "Minimum": minimum,
        "Maximum": maximum,
        "Mean": mean_value,
        "Standard_Deviation": std_value
    })

feature_report = pd.DataFrame(feature_rows)

feature_report.to_csv(
    RESULT_DIR / "feature_quality_report.csv",
    index=False
)

# ============================================================
# 9. GENERATE CATEGORY QUALITY REPORT
# ============================================================

category_rows = []

for category, stats in sorted(category_stats.items()):

    category_rows.append({
        "Attack_Category": category,
        "Records": stats["records"],
        "Benign_Records": stats["benign_records"],
        "Attack_Records": stats["attack_records"],
        "Missing_Feature_Cells": stats["missing_feature_cells"],
        "Infinite_Feature_Cells": stats["infinite_feature_cells"],
        "Duplicate_Rows_Within_Batches":
            stats["duplicate_rows_within_batches"]
    })

category_report = pd.DataFrame(category_rows)

category_report.to_csv(
    RESULT_DIR / "category_quality_report.csv",
    index=False
)

# ============================================================
# 10. GENERATE OVERALL SUMMARY
# ============================================================

total_missing = sum(
    item["missing"] for item in feature_stats.values()
)

total_positive_inf = sum(
    item["positive_infinity"] for item in feature_stats.values()
)

total_negative_inf = sum(
    item["negative_infinity"] for item in feature_stats.values()
)

summary = {
    "Total_Rows_Expected": total_rows_expected,
    "Total_Rows_Processed": total_rows,
    "Total_Batches": batch_number,
    "Total_Features_Audited": len(FEATURES),
    "Total_Categories": len(category_stats),
    "Total_Missing_Feature_Cells": total_missing,
    "Total_Positive_Infinity_Cells": total_positive_inf,
    "Total_Negative_Infinity_Cells": total_negative_inf,
    "Total_Infinity_Cells": total_positive_inf + total_negative_inf,
    "Duplicate_Rows_Within_Batches": duplicate_rows_within_batches,
    "Duplicate_Check_Scope":
        "Within each 100,000-row batch only; not a global duplicate count",
    "Missing_Metadata": dict(missing_metadata),
    "Label_Counts": dict(label_counts),
    "Elapsed_Seconds": round(time.time() - start_time, 2)
}

with open(RESULT_DIR / "overall_quality_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

# ============================================================
# 11. FINAL CONSOLE REPORT
# ============================================================

print("\n" + "=" * 70)
print("DATA QUALITY AUDIT COMPLETED")
print("=" * 70)

print(f"Rows processed: {total_rows:,}")
print(f"Expected rows: {total_rows_expected:,}")
print(f"Features audited: {len(FEATURES)}")
print(f"Categories found: {len(category_stats)}")

print(f"\nMissing feature cells: {total_missing:,}")

print(f"Positive infinity cells: {total_positive_inf:,}")
print(f"Negative infinity cells: {total_negative_inf:,}")

print(
    "Duplicate rows within batches: "
    f"{duplicate_rows_within_batches:,}"
)

print(f"\nReports saved in:\n{RESULT_DIR}")

print("\nElapsed time:", round(time.time() - start_time, 2), "seconds")

if total_rows != total_rows_expected:
    print("\nWARNING: Processed row count does not match Parquet metadata!")

print("\nNo dataset values were changed.")
print("=" * 70)
