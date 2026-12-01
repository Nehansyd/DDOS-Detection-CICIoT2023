
from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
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

OUTPUT_DIR = PROJECT_DIR / "dataset" / "experiment_B" / "raw"

SEED = 42
BATCH_SIZE = 100_000

LABEL_COL = "Label"
CATEGORY_COL = "Attack_Category"
SOURCE_COL = "Source_File"

SPLITS = {
    "train": OUTPUT_DIR / "train.parquet",
    "validation": OUTPUT_DIR / "validation.parquet",
    "test": OUTPUT_DIR / "test.parquet",
}


# ============================================================
# 2. CHECK INPUT AND PREVENT ACCIDENTAL OVERWRITING
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input dataset not found:\n{INPUT_FILE}"
    )

if any(path.exists() for path in SPLITS.values()):
    raise FileExistsError(
        "At least one Experiment B output already exists.\n"
        "The script will not overwrite existing files.\n"
        "Check the output folder before proceeding."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

parquet_file = pq.ParquetFile(INPUT_FILE)
source_schema = parquet_file.schema_arrow

required_columns = {
    LABEL_COL,
    CATEGORY_COL,
    SOURCE_COL,
}

available_columns = set(source_schema.names)

missing = required_columns - available_columns

if missing:
    raise ValueError(
        f"Required columns are missing: {sorted(missing)}"
    )

expected_total = parquet_file.metadata.num_rows

print("=" * 65)
print("EXPERIMENT B - RANDOM ROW-BASED DATASET SPLITTING")
print("=" * 65)
print(f"Input: {INPUT_FILE}")
print(f"Expected records: {expected_total:,}")
print(f"Batch size: {BATCH_SIZE:,}")
print(f"Random seed: {SEED}")
print()


# ============================================================
# 3. REPRODUCIBLE RANDOM GENERATOR FOR EACH GROUP
# ============================================================

rng_by_group = {}


def get_group_rng(label, category, source):
    """
    Each label/category/source combination gets its own
    reproducible random-number generator.
    """

    key = (
        int(label),
        str(category),
        str(source),
    )

    if key not in rng_by_group:
        key_text = f"{SEED}|{key[0]}|{key[1]}|{key[2]}"
        digest = hashlib.sha256(
            key_text.encode("utf-8")
        ).digest()

        group_seed = int.from_bytes(
            digest[:8],
            byteorder="little",
            signed=False,
        )

        rng_by_group[key] = np.random.default_rng(group_seed)

    return rng_by_group[key]


# ============================================================
# 4. INITIALIZE OUTPUT WRITERS AND AUDIT COUNTERS
# ============================================================

writers = {
    "train": None,
    "validation": None,
    "test": None,
}

split_counts = Counter()
category_counts = Counter()
source_counts = Counter()

processed_rows = 0


# ============================================================
# 5. PROCESS DATASET IN BATCHES
# ============================================================

try:
    for batch_number, record_batch in enumerate(
        parquet_file.iter_batches(
            batch_size=BATCH_SIZE
        ),
        start=1,
    ):

        df = record_batch.to_pandas()

        if df[
            [LABEL_COL, CATEGORY_COL, SOURCE_COL]
        ].isnull().any().any():
            raise ValueError(
                f"Missing split metadata in batch {batch_number}."
            )

        labels = df[LABEL_COL].to_numpy()

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                f"Unexpected label values in batch {batch_number}."
            )

        split_assignment = np.empty(
            len(df),
            dtype=object,
        )

        # Group records by label, category and source file.
        grouped = df.groupby(
            [LABEL_COL, CATEGORY_COL, SOURCE_COL],
            sort=False,
            dropna=False,
        )

        for (label, category, source), positions in grouped.indices.items():

            positions = np.asarray(positions)
            rng = get_group_rng(
                label,
                category,
                source,
            )

            random_values = rng.random(len(positions))

            if int(label) == 0:
                # Benign: 70% train, 15% validation, 15% test.

                split_assignment[
                    positions[random_values < 0.70]
                ] = "train"

                split_assignment[
                    positions[
                        (random_values >= 0.70)
                        & (random_values < 0.85)
                    ]
                ] = "validation"

                split_assignment[
                    positions[random_values >= 0.85]
                ] = "test"

            else:
                # Attack: 50% validation, 50% test.
                # No attack records enter training.

                split_assignment[
                    positions[random_values < 0.50]
                ] = "validation"

                split_assignment[
                    positions[random_values >= 0.50]
                ] = "test"

        df["_ExperimentB_Split"] = split_assignment

        # Write each split without adding the temporary column.
        for split_name, output_path in SPLITS.items():

            split_df = df.loc[
                df["_ExperimentB_Split"] == split_name
            ].drop(columns=["_ExperimentB_Split"])

            if split_df.empty:
                continue

            table = pa.Table.from_pandas(
                split_df,
                schema=source_schema,
                preserve_index=False,
                safe=False,
            )

            if writers[split_name] is None:
                writers[split_name] = pq.ParquetWriter(
                    output_path,
                    source_schema,
                    compression="zstd",
                )

            writers[split_name].write_table(table)

            # Record split totals.
            split_counts[split_name] += len(split_df)

            # Record label totals.
            for label, count in split_df[LABEL_COL].value_counts().items():
                category_counts[
                    (split_name, int(label), "ALL")
                ] += int(count)

            # Record category totals.
            category_group = split_df.groupby(
                [LABEL_COL, CATEGORY_COL],
                sort=False,
            ).size()

            for (label, category), count in category_group.items():
                category_counts[
                    (split_name, int(label), str(category))
                ] += int(count)

            # Record source-file totals.
            source_group = split_df.groupby(
                SOURCE_COL,
                sort=False,
            ).size()

            for source, count in source_group.items():
                source_counts[
                    (split_name, str(source))
                ] += int(count)

        processed_rows += len(df)

        print(
            f"Batch {batch_number}: "
            f"{processed_rows:,} / {expected_total:,} records processed"
        )

finally:
    for writer in writers.values():
        if writer is not None:
            writer.close()


# ============================================================
# 6. VERIFY OUTPUT FILES AND RECORD COUNTS
# ============================================================

print()
print("=" * 65)
print("VERIFYING EXPERIMENT B OUTPUTS")
print("=" * 65)

output_counts = {}

for split_name, output_path in SPLITS.items():

    if not output_path.exists():
        raise RuntimeError(
            f"Output file was not created: {output_path}"
        )

    output_file = pq.ParquetFile(output_path)

    output_counts[split_name] = (
        output_file.metadata.num_rows
    )

    print(
        f"{split_name.title():12s}: "
        f"{output_counts[split_name]:,} records"
    )

actual_total = sum(output_counts.values())

if actual_total != expected_total:
    raise RuntimeError(
        f"Record count mismatch! "
        f"Expected {expected_total:,}, got {actual_total:,}"
    )

train_file = pq.ParquetFile(SPLITS["train"])

train_attack_count = 0

for batch in train_file.iter_batches(
    columns=[LABEL_COL],
    batch_size=BATCH_SIZE,
):
    train_labels = batch.column(0).to_numpy()
    train_attack_count += int(
        np.sum(train_labels == 1)
    )

if train_attack_count != 0:
    raise RuntimeError(
        "Experiment B training set contains attack records."
    )


# ============================================================
# 7. SAVE CATEGORY AND SOURCE AUDIT REPORTS
# ============================================================

category_rows = []

for (split_name, label, category), count in category_counts.items():
    if category == "ALL":
        continue

    category_rows.append({
        "Split": split_name,
        "Label": label,
        "Attack_Category": category,
        "Records": count,
    })

pd.DataFrame(category_rows).to_csv(
    OUTPUT_DIR / "category_split_counts.csv",
    index=False,
)

source_rows = []

for (split_name, source), count in source_counts.items():
    source_rows.append({
        "Split": split_name,
        "Source_File": source,
        "Records": count,
    })

pd.DataFrame(source_rows).to_csv(
    OUTPUT_DIR / "source_split_counts.csv",
    index=False,
)


# ============================================================
# 8. SAVE FINAL VERIFICATION SUMMARY
# ============================================================

summary = {
    "Experiment": "Experiment B - Random Row-Based Split",
    "Random_Seed": SEED,
    "Expected_Total_Records": expected_total,
    "Processed_Records": processed_rows,
    "Output_Total_Records": actual_total,
    "Train_Records": output_counts["train"],
    "Validation_Records": output_counts["validation"],
    "Test_Records": output_counts["test"],
    "Training_Attack_Records": train_attack_count,
    "All_Records_Preserved": actual_total == expected_total,
    "Training_Contains_Only_Benign": train_attack_count == 0,
    "Source_File_Overlap_Expected": True,
    "Split_Ratios": {
        "Benign": {
            "Train": 0.70,
            "Validation": 0.15,
            "Test": 0.15,
        },
        "Attack": {
            "Train": 0.00,
            "Validation": 0.50,
            "Test": 0.50,
        },
    },
}

summary_path = OUTPUT_DIR / "experiment_B_verification.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# 9. FINAL RESULT
# ============================================================

print()
print("=" * 65)
print("EXPERIMENT B SPLITTING COMPLETED")
print("=" * 65)

print(f"All records preserved: {actual_total == expected_total}")
print(f"Training contains only benign: {train_attack_count == 0}")
print(f"Verification report: {summary_path}")

print()
print("Output files:")
for path in SPLITS.values():
    print(path)

print()
print("Audit reports:")
print(OUTPUT_DIR / "category_split_counts.csv")
print(OUTPUT_DIR / "source_split_counts.csv")

print()
print("IMPORTANT:")
print(
    "Source-file overlap between splits is intentional in "
    "Experiment B because records are randomly divided."
)
print(
    "Do not compare Experiment B directly with Experiment A "
    "without explaining their different split designs."
)
