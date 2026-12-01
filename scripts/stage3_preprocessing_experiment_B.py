
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "dataset" / "experiment_B" / "raw"
OUTPUT_DIR = ROOT / "dataset" / "experiment_B" / "processed"

INPUT_FILES = {
    "train": INPUT_DIR / "train.parquet",
    "validation": INPUT_DIR / "validation.parquet",
    "test": INPUT_DIR / "test.parquet",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

META = ["Attack_Category", "Label", "Source_File"]
COLUMNS = FEATURES + META

start_time = time.time()

print("=" * 70)
print("EXPERIMENT B: PREPROCESSING")
print("=" * 70)


# ============================================================
# 2. CHECK INPUT FILES AND PREVENT OVERWRITING
# ============================================================

for name, path in INPUT_FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} input file: {path}"
        )

OUTPUT_FILES = {
    name: OUTPUT_DIR / f"{name}.parquet"
    for name in INPUT_FILES
}

OTHER_OUTPUTS = [
    OUTPUT_DIR / "preprocessing_parameters.csv",
    OUTPUT_DIR / "preprocessing_summary.json",
]

existing = [
    path for path in list(OUTPUT_FILES.values()) + OTHER_OUTPUTS
    if path.exists()
]

if existing:
    raise FileExistsError(
        "Experiment B processed outputs already exist. "
        "This script will not overwrite them:\n"
        + "\n".join(str(path) for path in existing)
    )

train_parquet = pq.ParquetFile(INPUT_FILES["train"])

EXPECTED_ROWS = {
    name: pq.ParquetFile(path).metadata.num_rows
    for name, path in INPUT_FILES.items()
}

print("\nInput records:")

for name, count in EXPECTED_ROWS.items():
    print(f"{name.title():12s}: {count:,}")

print(f"\nNumerical features: {len(FEATURES)}")


# Check required columns in every split.
for name, path in INPUT_FILES.items():
    schema_names = set(pq.ParquetFile(path).schema_arrow.names)

    missing = set(COLUMNS) - schema_names

    if missing:
        raise ValueError(
            f"Missing columns in {name}: {sorted(missing)}"
        )


# ============================================================
# 3. VERIFY TRAINING CONTAINS ONLY BENIGN RECORDS
# ============================================================

print("\nSTEP 1: Checking training labels...")

training_attack_count = 0
training_benign_count = 0

for batch in train_parquet.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["Label"],
):
    labels = batch.column(0).to_numpy()

    training_attack_count += int(np.sum(labels == 1))
    training_benign_count += int(np.sum(labels == 0))

if training_attack_count != 0:
    raise ValueError(
        "Training contains attack records. Stopping preprocessing."
    )

if training_benign_count != EXPECTED_ROWS["train"]:
    raise ValueError(
        "Unexpected training labels or missing records."
    )

print(f"Benign training records: {training_benign_count:,}")
print(f"Attack training records: {training_attack_count:,}")
print("Training-only-benign check passed.")


# ============================================================
# 4. CALCULATE EXACT MEDIANS USING TRAINING DATA ONLY
# ============================================================

print("\nSTEP 2: Calculating exact benign training medians...")

TEMP_DIR = OUTPUT_DIR / "median_temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

temp_files = {
    feature: TEMP_DIR / f"{i}.bin"
    for i, feature in enumerate(FEATURES)
}

temp_handles = {
    feature: open(path, "wb")
    for feature, path in temp_files.items()
}

temp_counts = {feature: 0 for feature in FEATURES}

try:
    for batch_number, batch in enumerate(
        train_parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=FEATURES,
        ),
        start=1,
    ):

        df = batch.to_pandas()

        X = df[FEATURES].apply(
            pd.to_numeric,
            errors="coerce",
        ).to_numpy(
            dtype=np.float64,
            copy=True,
        )

        X[~np.isfinite(X)] = np.nan

        iat_index = FEATURES.index("IAT")

        # Negative IAT values are treated as invalid
        # when calculating the training median.
        X[X[:, iat_index] < 0, iat_index] = np.nan

        for j, feature in enumerate(FEATURES):

            valid = X[:, j]
            valid = valid[np.isfinite(valid)]

            if len(valid):
                valid.tofile(temp_handles[feature])
                temp_counts[feature] += len(valid)

        del df, X
        gc.collect()

        print(
            f"Median scan batch {batch_number} completed."
        )

finally:
    for handle in temp_handles.values():
        handle.close()


medians = {}

print("\nExact training medians:")

for feature in FEATURES:

    count = temp_counts[feature]

    if count == 0:
        raise ValueError(
            f"No valid training values found for {feature}."
        )

    values = np.memmap(
        temp_files[feature],
        dtype=np.float64,
        mode="r+",
        shape=(count,),
    )

    median = float(np.median(values))

    medians[feature] = median

    del values

    print(f"{feature}: {median}")


# ============================================================
# 5. FEATURE CLEANING FUNCTION
# ============================================================

def clean_features(df):
    """
    Convert features to numeric values.
    Replace non-finite values using training medians.
    Replace negative IAT using the training IAT median.
    """

    X = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy(
        dtype=np.float64,
        copy=True,
    )

    X[~np.isfinite(X)] = np.nan

    for j, feature in enumerate(FEATURES):

        X[:, j] = np.where(
            np.isnan(X[:, j]),
            medians[feature],
            X[:, j],
        )

    iat_index = FEATURES.index("IAT")

    X[:, iat_index] = np.where(
        X[:, iat_index] < 0,
        medians["IAT"],
        X[:, iat_index],
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite values remain after cleaning."
        )

    return X


# ============================================================
# 6. FIT STANDARD SCALER USING TRAINING DATA ONLY
# ============================================================

print("\nSTEP 3: Fitting StandardScaler on benign training data...")

scaler = StandardScaler()

for batch_number, batch in enumerate(
    train_parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS,
    ),
    start=1,
):

    df = batch.to_pandas()

    if not (df["Label"] == 0).all():
        raise ValueError(
            "Attack records detected during scaler fitting."
        )

    X = clean_features(df)

    scaler.partial_fit(X)

    del df, X
    gc.collect()

    print(
        f"Scaler fitting batch {batch_number} completed."
    )

print("StandardScaler fitting completed.")


# ============================================================
# 7. SAVE PREPROCESSING PARAMETERS
# ============================================================

parameter_report = pd.DataFrame({
    "Feature": FEATURES,
    "Training_Median": [medians[f] for f in FEATURES],
    "Scaler_Mean": scaler.mean_,
    "Scaler_Standard_Deviation": scaler.scale_,
})

parameter_report.to_csv(
    OUTPUT_DIR / "preprocessing_parameters.csv",
    index=False,
)


# ============================================================
# 8. TRANSFORM AND SAVE EACH SPLIT
# ============================================================

print("\nSTEP 4: Transforming train, validation and test...")

written_rows = {}
output_writers = {}

try:

    for split_name in ["train", "validation", "test"]:

        input_path = INPUT_FILES[split_name]
        output_path = OUTPUT_FILES[split_name]

        print(f"\nProcessing {split_name}...")

        input_parquet = pq.ParquetFile(input_path)

        writer = None
        total_written = 0

        for batch_number, batch in enumerate(
            input_parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=COLUMNS,
            ),
            start=1,
        ):

            df = batch.to_pandas()

            if split_name == "train":
                if not (df["Label"] == 0).all():
                    raise ValueError(
                        "Attack records found in training."
                    )

            transformed = scaler.transform(
                clean_features(df)
            ).astype(np.float32)

            output_df = pd.DataFrame(
                transformed,
                columns=FEATURES,
            )

            # Preserve original metadata.
            output_df["Attack_Category"] = (
                df["Attack_Category"].astype(str).to_numpy()
            )

            output_df["Label"] = (
                df["Label"].to_numpy(dtype=np.int8)
            )

            output_df["Source_File"] = (
                df["Source_File"].astype(str).to_numpy()
            )

            table = pa.Table.from_pandas(
                output_df,
                preserve_index=False,
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    output_path,
                    table.schema,
                    compression="zstd",
                )

            writer.write_table(table)

            total_written += len(output_df)

            print(
                f"{split_name}: "
                f"{total_written:,} / "
                f"{EXPECTED_ROWS[split_name]:,} records"
            )

            del df, transformed, output_df, table
            gc.collect()

        if writer is not None:
            writer.close()

        if total_written != EXPECTED_ROWS[split_name]:
            raise ValueError(
                f"{split_name} count mismatch: "
                f"expected {EXPECTED_ROWS[split_name]:,}, "
                f"wrote {total_written:,}"
            )

        written_rows[split_name] = total_written


finally:
    for writer in output_writers.values():
        writer.close()


# ============================================================
# 9. VERIFY OUTPUT DATASETS
# ============================================================

print("\nSTEP 5: Verifying processed datasets...")

verification = {}

for split_name, output_path in OUTPUT_FILES.items():

    if not output_path.exists():
        raise FileNotFoundError(output_path)

    output_parquet = pq.ParquetFile(output_path)

    actual_rows = output_parquet.metadata.num_rows

    if actual_rows != EXPECTED_ROWS[split_name]:
        raise ValueError(
            f"Output verification failed for {split_name}."
        )

    verification[split_name] = actual_rows

    print(f"{split_name.title()}: {actual_rows:,} records")


if sum(verification.values()) != sum(EXPECTED_ROWS.values()):
    raise ValueError(
        "Total processed records do not match raw Experiment B."
    )


# Verify labels in processed training data.
processed_train = pq.ParquetFile(OUTPUT_FILES["train"])

processed_train_attacks = 0

for batch in processed_train.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["Label"],
):
    processed_train_attacks += int(
        np.sum(batch.column(0).to_numpy() == 1)
    )

if processed_train_attacks != 0:
    raise ValueError(
        "Processed training contains attack records."
    )


# ============================================================
# 10. SAVE SUMMARY
# ============================================================

summary = {
    "Experiment": "Experiment B",
    "Preprocessing_Method": (
        "Same preprocessing methodology as Experiment A, "
        "with Experiment B-specific training parameters."
    ),
    "Original_Records": sum(EXPECTED_ROWS.values()),
    "Processed_Records": sum(verification.values()),
    "Features": len(FEATURES),
    "Feature_Count": len(FEATURES),
    "Split_Records": verification,
    "Training_Benign_Records": training_benign_count,
    "Training_Attack_Records": processed_train_attacks,
    "Training_Contains_Benign_Only": (
        processed_train_attacks == 0
    ),
    "Imputation": (
        "Exact medians calculated using benign training data only."
    ),
    "Scaler": (
        "StandardScaler fitted using benign training data only."
    ),
    "Negative_IAT": (
        "Negative values replaced using benign training IAT median."
    ),
    "Non_Finite_Values": (
        "NaN and positive/negative infinity replaced using "
        "training medians."
    ),
    "Zero_TTL": "Preserved.",
    "Duplicates": "Preserved.",
    "Output_Dtype": "float32 for numerical features.",
    "Elapsed_Seconds": round(time.time() - start_time, 2),
}

summary_path = OUTPUT_DIR / "preprocessing_summary.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# 11. CLEAN TEMPORARY FILES
# ============================================================

for path in temp_files.values():
    path.unlink(missing_ok=True)

TEMP_DIR.rmdir()


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT B PREPROCESSING COMPLETED")
print("=" * 70)

print(f"Original records: {sum(EXPECTED_ROWS.values()):,}")
print(f"Processed records: {sum(verification.values()):,}")

for split_name, count in verification.items():
    print(f"{split_name.title():12s}: {count:,}")

print("\nTraining attack records:", processed_train_attacks)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nParameter report:")
print(OUTPUT_DIR / "preprocessing_parameters.csv")

print("\nSummary:")
print(summary_path)

print("\nElapsed time:", round(time.time() - start_time, 2), "seconds")

print("\nOriginal Experiment A and raw Experiment B files remain unchanged.")
print("=" * 70)
