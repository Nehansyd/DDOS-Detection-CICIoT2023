
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pathlib import Path
from collections import defaultdict
from sklearn.preprocessing import StandardScaler

import random
import json
import time
import gc

# ============================================================
# STAGE 3: PREPROCESSING AND SOURCE-AWARE SPLITTING
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "dataset" / "processed" / "consolidated_dataset.parquet"
OUTPUT = ROOT / "dataset" / "processed" / "stage3"

OUTPUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100_000
SEED = 42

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

META = ["Attack_Category", "Label", "Source_File"]
COLUMNS = FEATURES + META

random.seed(SEED)

if not INPUT.exists():
    raise FileNotFoundError(INPUT)

parquet = pq.ParquetFile(INPUT)
EXPECTED_ROWS = parquet.metadata.num_rows

start_time = time.time()

print("=" * 70)
print("STAGE 3: PREPROCESSING")
print("=" * 70)

print(f"Input records: {EXPECTED_ROWS:,}")
print(f"Features: {len(FEATURES)}")

# ============================================================
# STEP 1: BUILD SOURCE-FILE INVENTORY
# ============================================================

print("\nSTEP 1: Inspecting source files...")

source_info = {}

for batch in parquet.iter_batches(
    batch_size=BATCH_SIZE,
    columns=META
):

    df = batch.to_pandas()

    grouped = df.groupby(
        ["Source_File", "Attack_Category", "Label"],
        dropna=False
    ).size()

    for (source, category, label), count in grouped.items():

        source = str(source)
        category = str(category)
        label = int(label)

        if source not in source_info:

            source_info[source] = {
                "category": category,
                "label": label,
                "rows": 0
            }

        info = source_info[source]

        if info["category"] != category or info["label"] != label:
            raise ValueError(
                f"Inconsistent source information: {source}"
            )

        info["rows"] += int(count)

    del df, grouped
    gc.collect()

benign_files = sorted(
    source for source, info in source_info.items()
    if info["label"] == 0
)

attack_files_by_category = defaultdict(list)

for source, info in source_info.items():

    if info["label"] == 1:
        attack_files_by_category[info["category"]].append(source)

print(f"Source files: {len(source_info)}")
print(f"Benign source files: {len(benign_files)}")
print(
    f"Attack source files: "
    f"{sum(len(x) for x in attack_files_by_category.values())}"
)

if len(benign_files) < 3:
    raise ValueError(
        "At least three benign source files are needed."
    )

# ============================================================
# STEP 2: SOURCE-FILE SPLITTING
# ============================================================

print("\nSTEP 2: Assigning source files...")

rng = random.Random(SEED)

benign_shuffled = benign_files.copy()
rng.shuffle(benign_shuffled)

n = len(benign_shuffled)

n_train = max(1, n // 2)
n_val = max(1, (n - n_train) // 2)

assignments = {}

for source in benign_shuffled[:n_train]:
    assignments[source] = "train"

for source in benign_shuffled[n_train:n_train + n_val]:
    assignments[source] = "validation"

for source in benign_shuffled[n_train + n_val:]:
    assignments[source] = "test"

# Attack captures are assigned separately within each category.
# A category with one source file is assigned to test.
# Categories with multiple files are distributed across
# validation and test.

for category in sorted(attack_files_by_category):

    files = sorted(attack_files_by_category[category])
    rng.shuffle(files)

    if len(files) == 1:

        assignments[files[0]] = "test"

    else:

        for i, source in enumerate(files):

            assignments[source] = (
                "validation" if i % 2 == 0 else "test"
            )

if set(assignments) != set(source_info):
    raise ValueError("Some source files were not assigned.")

manifest_rows = []

for source, info in source_info.items():

    manifest_rows.append({
        "Source_File": source,
        "Attack_Category": info["category"],
        "Label": info["label"],
        "Records": info["rows"],
        "Split": assignments[source]
    })

manifest = pd.DataFrame(manifest_rows)

manifest.to_csv(
    OUTPUT / "source_split_manifest.csv",
    index=False
)

split_expected = defaultdict(int)

for source, info in source_info.items():
    split_expected[assignments[source]] += info["rows"]

print("\nSplit assignment:")

for split in ["train", "validation", "test"]:
    print(
        f"{split}: {split_expected[split]:,} records"
    )

# Ensure training consists only of benign source files.
for source, split in assignments.items():

    if split == "train" and source_info[source]["label"] != 0:
        raise ValueError("Attack source assigned to training.")

# ============================================================
# STEP 3: CALCULATE TRAINING-ONLY MEDIANS
# ============================================================

print("\nSTEP 3: Calculating benign training medians...")

# To calculate exact medians without retaining all 39 features
# in memory, write valid training values to temporary binary
# files, then use numpy.memmap for exact median calculation.

TEMP_DIR = OUTPUT / "median_temp"
TEMP_DIR.mkdir(exist_ok=True)

temp_files = {
    feature: TEMP_DIR / f"{i}.bin"
    for i, feature in enumerate(FEATURES)
}

temp_handles = {
    feature: open(path, "wb")
    for feature, path in temp_files.items()
}

temp_counts = defaultdict(int)

try:

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS
    ):

        df = batch.to_pandas()

        train_mask = (
            df["Source_File"].astype(str)
            .map(assignments)
            .eq("train")
        )

        train = df.loc[train_mask]

        if not train.empty:

            for feature in FEATURES:

                values = pd.to_numeric(
                    train[feature],
                    errors="coerce"
                ).to_numpy(
                    dtype=np.float64,
                    copy=True
                )

                values[~np.isfinite(values)] = np.nan

                if feature == "IAT":
                    values[values < 0] = np.nan

                valid = values[np.isfinite(values)]

                if len(valid):

                    valid.tofile(temp_handles[feature])
                    temp_counts[feature] += len(valid)

        del df, train
        gc.collect()

finally:

    for handle in temp_handles.values():
        handle.close()

medians = {}

print("\nCalculating exact medians...")

for feature in FEATURES:

    count = temp_counts[feature]

    if count == 0:
        raise ValueError(
            f"No valid training values for {feature}"
        )

    values = np.memmap(
        temp_files[feature],
        dtype=np.float64,
        mode="r+",
        shape=(count,)
    )

    median = float(np.median(values))

    medians[feature] = median

    del values

    print(f"{feature}: {median}")

# ============================================================
# STEP 4: FIT SCALER USING BENIGN TRAINING DATA ONLY
# ============================================================

print("\nSTEP 4: Fitting StandardScaler...")

scaler = StandardScaler()

for batch in parquet.iter_batches(
    batch_size=BATCH_SIZE,
    columns=COLUMNS
):

    df = batch.to_pandas()

    train_mask = (
        df["Source_File"].astype(str)
        .map(assignments)
        .eq("train")
    )

    train = df.loc[train_mask]

    if not train.empty:

        X = train[FEATURES].apply(
            pd.to_numeric,
            errors="coerce"
        ).to_numpy(
            dtype=np.float64,
            copy=True
        )

        X[~np.isfinite(X)] = np.nan

        for j, feature in enumerate(FEATURES):

            X[:, j] = np.where(
                np.isnan(X[:, j]),
                medians[feature],
                X[:, j]
            )

        iat_index = FEATURES.index("IAT")

        X[:, iat_index] = np.where(
            X[:, iat_index] < 0,
            medians["IAT"],
            X[:, iat_index]
        )

        scaler.partial_fit(X)

    del df, train
    gc.collect()

# Save preprocessing parameters.

parameter_report = pd.DataFrame({
    "Feature": FEATURES,
    "Training_Median": [medians[f] for f in FEATURES],
    "Scaler_Mean": scaler.mean_,
    "Scaler_Standard_Deviation": scaler.scale_
})

parameter_report.to_csv(
    OUTPUT / "preprocessing_parameters.csv",
    index=False
)

# ============================================================
# STEP 5: TRANSFORM FEATURES
# ============================================================

print("\nSTEP 5: Transforming and saving datasets...")

writers = {}
written_rows = defaultdict(int)

def transform_features(df):

    X = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(
        dtype=np.float64,
        copy=True
    )

    X[~np.isfinite(X)] = np.nan

    for j, feature in enumerate(FEATURES):

        X[:, j] = np.where(
            np.isnan(X[:, j]),
            medians[feature],
            X[:, j]
        )

    iat_index = FEATURES.index("IAT")

    X[:, iat_index] = np.where(
        X[:, iat_index] < 0,
        medians["IAT"],
        X[:, iat_index]
    )

    return scaler.transform(X).astype(np.float32)

try:

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS
    ):

        df = batch.to_pandas()

        split_series = (
            df["Source_File"].astype(str)
            .map(assignments)
        )

        if split_series.isna().any():
            raise ValueError("Unassigned source file found.")

        for split in ["train", "validation", "test"]:

            mask = split_series.eq(split)

            part = df.loc[mask].copy()

            if part.empty:
                continue

            if split == "train":

                if not (part["Label"] == 0).all():
                    raise ValueError(
                        "Training set contains attack traffic."
                    )

            transformed = transform_features(part)

            output_df = pd.DataFrame(
                transformed,
                columns=FEATURES
            )

            output_df["Attack_Category"] = (
                part["Attack_Category"].astype(str).to_numpy()
            )

            output_df["Label"] = (
                part["Label"].to_numpy(dtype=np.int8)
            )

            output_df["Source_File"] = (
                part["Source_File"].astype(str).to_numpy()
            )

            table = pa.Table.from_pandas(
                output_df,
                preserve_index=False
            )

            if split not in writers:

                output_path = OUTPUT / f"{split}.parquet"

                writers[split] = pq.ParquetWriter(
                    output_path,
                    table.schema,
                    compression="zstd"
                )

            writers[split].write_table(table)

            written_rows[split] += len(output_df)

            del output_df, table, transformed, part

        print(
            f"Processed batch {sum(written_rows.values()):,} "
            f"output records | "
            f"Train={written_rows['train']:,} | "
            f"Validation={written_rows['validation']:,} | "
            f"Test={written_rows['test']:,}"
        )

        del df
        gc.collect()

finally:

    for writer in writers.values():
        writer.close()

# ============================================================
# STEP 6: VERIFY OUTPUT DATASETS
# ============================================================

print("\nSTEP 6: Verifying output datasets...")

verification = {}

for split in ["train", "validation", "test"]:

    path = OUTPUT / f"{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    pf = pq.ParquetFile(path)

    actual = pf.metadata.num_rows

    if actual != written_rows[split]:
        raise ValueError(
            f"Output count mismatch: {split}"
        )

    if actual != split_expected[split]:
        raise ValueError(
            f"Expected count mismatch: {split}"
        )

    verification[split] = actual

    print(f"{split}: {actual:,} records")

if sum(verification.values()) != EXPECTED_ROWS:
    raise ValueError(
        "Total output rows do not match original dataset."
    )

# Verify training contains benign records only.
train_labels = defaultdict(int)

train_pf = pq.ParquetFile(OUTPUT / "train.parquet")

for batch in train_pf.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["Label"]
):

    labels = batch.column(0).to_numpy()

    for label, count in zip(*np.unique(labels, return_counts=True)):
        train_labels[int(label)] += int(count)

if train_labels.get(1, 0) != 0:
    raise ValueError(
        "Training output contains attack records."
    )

# ============================================================
# STEP 7: SAVE SUMMARY
# ============================================================

summary = {

    "original_rows": EXPECTED_ROWS,

    "processed_rows": sum(verification.values()),

    "features": len(FEATURES),

    "source_files": len(source_info),

    "benign_source_files": len(benign_files),

    "split_records": verification,

    "training_label_counts": dict(train_labels),

    "training_contains_benign_only": True,

    "imputation_statistics":
        "Exact medians calculated from benign training data only",

    "scaler_fit":
        "StandardScaler fitted using benign training data only",

    "negative_iat_handling":
        "Negative values replaced using benign training median",

    "zero_ttl_handling":
        "Preserved",

    "duplicate_handling":
        "Preserved",

    "random_seed": SEED,

    "elapsed_seconds": round(time.time() - start_time, 2)
}

with open(
    OUTPUT / "preprocessing_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=4)

# Remove temporary median files.
for path in temp_files.values():
    path.unlink(missing_ok=True)

TEMP_DIR.rmdir()

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("STAGE 3 PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Original records: {EXPECTED_ROWS:,}")
print(f"Processed records: {sum(verification.values()):,}")

for split, count in verification.items():
    print(f"{split}: {count:,}")

print("\nTraining label counts:", dict(train_labels))

print(f"\nOutput folder:\n{OUTPUT}")

print(
    "\nElapsed time:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nOriginal consolidated dataset remains unchanged.")
print("=" * 70)
