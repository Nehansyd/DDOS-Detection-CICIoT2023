import os
from pathlib import Path
from collections import defaultdict

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ============================================================
# 1. CONFIGURATION
# ============================================================

CANDIDATE_DIRS = [
    Path("dataset/extracted/CSV/CSV"),
    Path("dataset/extracted/CSV")
]

OUTPUT_DIR = Path("dataset/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "consolidated_dataset.parquet"
TEMP_FILE = OUTPUT_DIR / "consolidated_dataset.tmp.parquet"

CHUNK_SIZE = 100_000

EXPECTED_FILE_COUNT = 309
EXPECTED_ROW_COUNT = 46_776_700

BENIGN_CATEGORY = "Benign_Final"

# ============================================================
# 2. VERIFIED 39 FEATURES
# ============================================================

FEATURES = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IGMP",
    "IPv",
    "LLC",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Variance"
]

OUTPUT_SCHEMA = pa.schema(
    [pa.field(name, pa.float64()) for name in FEATURES] +
    [
        pa.field("Attack_Category", pa.string()),
        pa.field("Label", pa.int8()),
        pa.field("Source_File", pa.string())
    ]
)

# ============================================================
# 3. FIND INDIVIDUAL CSV FILES
# ============================================================

def find_dataset():

    for directory in CANDIDATE_DIRS:

        if not directory.exists():
            continue

        files = sorted([
            file for file in directory.rglob("*.csv")
            if "MERGED_CSV" not in {
                part.upper() for part in file.parts
            }
        ])

        if len(files) == EXPECTED_FILE_COUNT:
            return directory, files

    raise RuntimeError(
        "Could not find the expected 309 individual CSV files. "
        "Check your dataset directory."
    )

# ============================================================
# 4. VERIFY FEATURE SCHEMA
# ============================================================

def verify_headers(files):

    print("\nSTEP 1: VERIFYING CSV HEADERS")

    errors = []

    for index, file in enumerate(files, start=1):

        try:

            columns = [
                str(column).strip()
                for column in pd.read_csv(file, nrows=0).columns
            ]

            if columns != FEATURES:

                errors.append(
                    f"Schema mismatch: {file}"
                )

        except Exception as error:

            errors.append(
                f"Error reading {file}: {error}"
            )

        if index % 50 == 0 or index == len(files):

            print(
                f"Checked {index}/{len(files)} files"
            )

    if errors:

        for error in errors:
            print(error)

        raise RuntimeError(
            "Feature schema validation failed."
        )

    print(
        "SUCCESS: All files contain the same 39 features "
        "in the correct order."
    )

# ============================================================
# 5. MAIN CONSOLIDATION
# ============================================================

def main():

    print("=" * 70)
    print("CICIoT2023 DATASET CONSOLIDATION")
    print("=" * 70)

    data_root, files = find_dataset()

    print(f"Dataset directory: {data_root.resolve()}")
    print(f"CSV files found: {len(files)}")

    if len(files) != EXPECTED_FILE_COUNT:

        raise RuntimeError(
            "Unexpected number of CSV files."
        )

    verify_headers(files)

    if TEMP_FILE.exists():
        TEMP_FILE.unlink()

    total_rows = 0
    benign_rows = 0
    attack_rows = 0

    category_rows = defaultdict(int)
    category_files = defaultdict(int)

    writer = None

    print("\nSTEP 2: CONSOLIDATING DATASET")

    try:

        writer = pq.ParquetWriter(
            str(TEMP_FILE),
            OUTPUT_SCHEMA,
            compression="snappy",
            use_dictionary=[
                "Attack_Category",
                "Source_File"
            ]
        )

        for file_index, file in enumerate(files, start=1):

            category = file.parent.name

            # Binary label generation
            label = (
                0 if category == BENIGN_CATEGORY else 1
            )

            source_file = file.relative_to(
                data_root
            ).as_posix()

            category_files[category] += 1

            file_rows = 0

            print(
                f"\n[{file_index}/{len(files)}] "
                f"{category}/{file.name}"
            )

            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                low_memory=False
            ):

                chunk.columns = [
                    str(column).strip()
                    for column in chunk.columns
                ]

                # Convert all 39 features to float64.
                arrays = []

                for feature in FEATURES:

                    numeric = pd.to_numeric(
                        chunk[feature],
                        errors="raise"
                    )

                    arrays.append(
                        pa.array(
                            numeric,
                            type=pa.float64(),
                            from_pandas=True
                        )
                    )

                row_count = len(chunk)

                # Additional metadata columns
                arrays.extend([

                    pa.array(
                        [category] * row_count,
                        type=pa.string()
                    ),

                    pa.array(
                        [label] * row_count,
                        type=pa.int8()
                    ),

                    pa.array(
                        [source_file] * row_count,
                        type=pa.string()
                    )

                ])

                table = pa.Table.from_arrays(
                    arrays,
                    schema=OUTPUT_SCHEMA
                )

                writer.write_table(table)

                file_rows += row_count
                total_rows += row_count

                category_rows[category] += row_count

                if label == 0:
                    benign_rows += row_count
                else:
                    attack_rows += row_count

            print(
                f"Rows processed: {file_rows:,}"
            )

    except Exception:

        if writer is not None:
            writer.close()
            writer = None

        TEMP_FILE.unlink(missing_ok=True)

        raise

    finally:

        if writer is not None:
            writer.close()

    # ========================================================
    # 6. VERIFY OUTPUT
    # ========================================================

    print("\nSTEP 3: VERIFYING CONSOLIDATED DATASET")

    metadata = pq.ParquetFile(TEMP_FILE).metadata

    parquet_rows = metadata.num_rows
    parquet_columns = metadata.num_columns

    if parquet_rows != total_rows:

        TEMP_FILE.unlink(missing_ok=True)

        raise RuntimeError(
            "Parquet record count does not match "
            "the processed record count."
        )

    if total_rows != EXPECTED_ROW_COUNT:

        print(
            f"WARNING: Expected {EXPECTED_ROW_COUNT:,} "
            f"records, but processed {total_rows:,}."
        )

    else:

        print("SUCCESS: Record count matches inventory.")

    os.replace(TEMP_FILE, OUTPUT_FILE)

    # ========================================================
    # 7. CATEGORY SUMMARY
    # ========================================================

    category_summary = pd.DataFrame([

        {
            "Attack_Category": category,
            "CSV_Files": category_files[category],
            "Rows": category_rows[category],
            "Binary_Label": (
                0 if category == BENIGN_CATEGORY else 1
            )
        }

        for category in sorted(category_rows)

    ])

    category_summary.to_csv(
        OUTPUT_DIR / "consolidation_category_summary.csv",
        index=False
    )

    # ========================================================
    # 8. OVERALL SUMMARY
    # ========================================================

    summary = pd.DataFrame([

        ["CSV files processed", len(files)],
        ["Total records", total_rows],
        ["Parquet records verified", parquet_rows],
        ["Total columns", parquet_columns],
        ["Original features", len(FEATURES)],
        ["Benign records", benign_rows],
        ["Attack records", attack_rows],
        ["Attack categories including benign", len(category_rows)],
        ["Sampling", "None"],
        ["Duplicate removal", "Not performed"],
        ["Missing-value treatment", "Not performed"],
        ["Scaling", "Not performed"],
        ["Feature selection", "Not performed"]

    ], columns=["Metric", "Value"])

    summary.to_csv(
        OUTPUT_DIR / "consolidation_summary.csv",
        index=False
    )

    # ========================================================
    # 9. FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("CONSOLIDATION COMPLETED")
    print("=" * 70)

    print(f"Files processed: {len(files)}")
    print(f"Total records: {total_rows:,}")
    print(f"Benign records: {benign_rows:,}")
    print(f"Attack records: {attack_rows:,}")
    print(f"Total columns: {parquet_columns}")

    print(f"\nOutput file: {OUTPUT_FILE.resolve()}")

    print("\nReports saved:")
    print("consolidation_summary.csv")
    print("consolidation_category_summary.csv")

    print("=" * 70)


if __name__ == "__main__":
    main()