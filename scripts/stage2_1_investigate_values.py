
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from collections import defaultdict
import time

# ============================================================
# STAGE 2.1: INVESTIGATE UNUSUAL DATA VALUES
# Full dataset scan. No cleaning or modification.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "dataset" / "processed"
    / "consolidated_dataset.parquet"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "stage2_1_investigation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100_000
MAX_EXAMPLES_PER_ISSUE = 1000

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

READ_COLUMNS = FEATURES + METADATA

print("=" * 70)
print("STAGE 2.1 - INVESTIGATION OF UNUSUAL VALUES")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

parquet_file = pq.ParquetFile(INPUT_FILE)
expected_rows = parquet_file.metadata.num_rows

# ------------------------------------------------------------
# INITIALIZE COUNTERS
# ------------------------------------------------------------

issues = [
    "Missing_Std",
    "Missing_Variance",
    "Missing_Both_Std_Variance",
    "Positive_Infinity_Rate",
    "Negative_IAT",
    "Zero_Time_To_Live"
]

source_counts = defaultdict(lambda: defaultdict(int))
category_counts = defaultdict(lambda: defaultdict(int))

examples = {issue: [] for issue in issues}

total_counts = defaultdict(int)

rows_processed = 0
batch_number = 0

start_time = time.time()

# ------------------------------------------------------------
# PROCESS COMPLETE DATASET
# ------------------------------------------------------------

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=READ_COLUMNS
):

    batch_number += 1
    df = batch.to_pandas()

    rows_processed += len(df)

    std = pd.to_numeric(df["Std"], errors="coerce").to_numpy(
        dtype=np.float64
    )

    variance = pd.to_numeric(
        df["Variance"], errors="coerce"
    ).to_numpy(dtype=np.float64)

    rate = pd.to_numeric(df["Rate"], errors="coerce").to_numpy(
        dtype=np.float64
    )

    iat = pd.to_numeric(df["IAT"], errors="coerce").to_numpy(
        dtype=np.float64
    )

    ttl = pd.to_numeric(
        df["Time_To_Live"], errors="coerce"
    ).to_numpy(dtype=np.float64)

    masks = {
        "Missing_Std": np.isnan(std),
        "Missing_Variance": np.isnan(variance),
        "Missing_Both_Std_Variance":
            np.isnan(std) & np.isnan(variance),
        "Positive_Infinity_Rate": np.isposinf(rate),
        "Negative_IAT": np.isfinite(iat) & (iat < 0),
        "Zero_Time_To_Live": np.isfinite(ttl) & (ttl == 0)
    }

    # --------------------------------------------------------
    # COUNT EACH ISSUE BY SOURCE FILE AND CATEGORY
    # --------------------------------------------------------

    for issue, mask in masks.items():

        count = int(mask.sum())
        total_counts[issue] += count

        if count == 0:
            continue

        affected = df.loc[
            mask,
            ["Source_File", "Attack_Category"]
        ]

        source_group = affected.groupby("Source_File").size()

        for source, value in source_group.items():
            source_counts[str(source)][issue] += int(value)

        category_group = affected.groupby("Attack_Category").size()

        for category, value in category_group.items():
            category_counts[str(category)][issue] += int(value)

        # ----------------------------------------------------
        # SAVE A LIMITED NUMBER OF EXAMPLE RECORDS
        # ----------------------------------------------------

        remaining = MAX_EXAMPLES_PER_ISSUE - len(examples[issue])

        if remaining > 0:

            selected = df.loc[mask].head(remaining).copy()

            selected.insert(0, "Investigated_Issue", issue)

            examples[issue].append(selected)

    print(
        f"Batch {batch_number:,} | "
        f"Processed {rows_processed:,} / {expected_rows:,}"
    )

# ============================================================
# SAVE ISSUE TOTALS
# ============================================================

summary_rows = []

for issue in issues:

    summary_rows.append({
        "Issue": issue,
        "Affected_Records": total_counts[issue]
    })

pd.DataFrame(summary_rows).to_csv(
    OUTPUT_DIR / "issue_totals.csv",
    index=False
)

# ============================================================
# SAVE SOURCE FILE REPORT
# ============================================================

source_rows = []

for source, counts in source_counts.items():

    row = {"Source_File": source}

    for issue in issues:
        row[issue] = counts[issue]

    source_rows.append(row)

source_report = pd.DataFrame(source_rows)

if not source_report.empty:
    source_report["Total_Affected_Issue_Counts"] = (
        source_report[issues].sum(axis=1)
    )

    source_report = source_report.sort_values(
        "Total_Affected_Issue_Counts",
        ascending=False
    )

source_report.to_csv(
    OUTPUT_DIR / "source_file_investigation.csv",
    index=False
)

# ============================================================
# SAVE CATEGORY REPORT
# ============================================================

category_rows = []

for category, counts in category_counts.items():

    row = {"Attack_Category": category}

    for issue in issues:
        row[issue] = counts[issue]

    category_rows.append(row)

category_report = pd.DataFrame(category_rows)

if not category_report.empty:
    category_report["Total_Affected_Issue_Counts"] = (
        category_report[issues].sum(axis=1)
    )

    category_report = category_report.sort_values(
        "Total_Affected_Issue_Counts",
        ascending=False
    )

category_report.to_csv(
    OUTPUT_DIR / "category_investigation.csv",
    index=False
)

# ============================================================
# SAVE EXAMPLE RECORDS
# ============================================================

example_frames = []

for issue, frames in examples.items():

    if frames:
        example_frames.extend(frames)

if example_frames:

    all_examples = pd.concat(
        example_frames,
        ignore_index=True
    )

    all_examples.to_csv(
        OUTPUT_DIR / "affected_record_examples.csv",
        index=False
    )

# ============================================================
# FINAL REPORT
# ============================================================

elapsed = round(time.time() - start_time, 2)

print("\n" + "=" * 70)
print("STAGE 2.1 INVESTIGATION COMPLETED")
print("=" * 70)

print(f"Rows processed: {rows_processed:,}")
print(f"Expected rows: {expected_rows:,}")

print("\nISSUE TOTALS")

for issue in issues:
    print(f"{issue}: {total_counts[issue]:,}")

print(f"\nElapsed time: {elapsed} seconds")

print(f"\nReports saved in:\n{OUTPUT_DIR}")

if rows_processed != expected_rows:
    print("\nWARNING: Row count mismatch!")

print("\nOriginal dataset was not modified.")
print("=" * 70)
