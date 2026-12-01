
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "dataset" / "experiment_B" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "experiment_B" / "processed"

REPORT_DIR = (
    ROOT / "results" / "experiment_B_preprocessing_verification"
)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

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

BATCH_SIZE = 100_000

print("=" * 70)
print("EXPERIMENT B - PREPROCESSING VERIFICATION")
print("=" * 70)


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

for split in SPLITS:

    raw_path = RAW_DIR / f"{split}.parquet"
    processed_path = PROCESSED_DIR / f"{split}.parquet"

    if not raw_path.exists():
        raise FileNotFoundError(raw_path)

    if not processed_path.exists():
        raise FileNotFoundError(processed_path)

PARAMETER_FILE = PROCESSED_DIR / "preprocessing_parameters.csv"
SUMMARY_FILE = PROCESSED_DIR / "preprocessing_summary.json"

for path in [PARAMETER_FILE, SUMMARY_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)


# ============================================================
# 3. LOAD PREPROCESSING REPORTS
# ============================================================

with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
    preprocessing_summary = json.load(file)

parameters = pd.read_csv(PARAMETER_FILE)

checks = {}
split_results = {}
processed_group_counts = {}
feature_results = []

print("\nSTEP 1: Checking preprocessing reports...")

checks["Correct_Feature_Count"] = bool(
    preprocessing_summary.get("Feature_Count") == len(FEATURES)
)

checks["Parameter_Report_Feature_Count"] = bool(
    len(parameters) == len(FEATURES)
)

checks["Parameter_Feature_Order_Correct"] = bool(
    parameters["Feature"].tolist() == FEATURES
)

parameter_columns = [
    "Training_Median",
    "Scaler_Mean",
    "Scaler_Standard_Deviation",
]

checks["Parameters_Are_Finite"] = bool(
    np.isfinite(
        parameters[parameter_columns].to_numpy(dtype=np.float64)
    ).all()
)

checks["Scaler_Scales_Are_Positive"] = bool(
    (parameters["Scaler_Standard_Deviation"] > 0).all()
)

print("Feature count:", len(FEATURES))
print("Parameter rows:", len(parameters))


# ============================================================
# 4. VERIFY EACH RAW AND PROCESSED SPLIT
# ============================================================

print("\nSTEP 2: Checking processed Parquet files...")

for split in SPLITS:

    print(f"\nChecking {split.upper()}...")

    raw_path = RAW_DIR / f"{split}.parquet"
    processed_path = PROCESSED_DIR / f"{split}.parquet"

    raw_pf = pq.ParquetFile(raw_path)
    processed_pf = pq.ParquetFile(processed_path)

    raw_rows = raw_pf.metadata.num_rows
    processed_rows = processed_pf.metadata.num_rows

    split_results[split] = {
        "Raw_Records": int(raw_rows),
        "Processed_Records": int(processed_rows),
    }

    checks[f"{split}_Record_Count_Preserved"] = bool(
        raw_rows == processed_rows
    )

    print(f"Raw records:       {raw_rows:,}")
    print(f"Processed records: {processed_rows:,}")

    # Check column names and order.
    schema_names = processed_pf.schema_arrow.names

    checks[f"{split}_Feature_And_Metadata_Columns_Correct"] = bool(
        schema_names == COLUMNS
    )

    # Check numerical feature data types.
    feature_types = {
        name: str(processed_pf.schema_arrow.field(name).type)
        for name in FEATURES
    }

    checks[f"{split}_Numerical_Features_Are_Float32"] = bool(
        all(dtype == "float" for dtype in feature_types.values())
    )

    # Initialize counters.
    null_counts = Counter()
    nonfinite_counts = Counter()
    label_counts = Counter()
    group_counts = Counter()

    scaled_sums = np.zeros(len(FEATURES), dtype=np.float64)
    scaled_squared_sums = np.zeros(len(FEATURES), dtype=np.float64)

    numeric_rows = 0

    for batch_number, batch in enumerate(
        processed_pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=COLUMNS,
        ),
        start=1,
    ):

        df = batch.to_pandas()

        # Check missing feature values.
        for feature in FEATURES:

            missing_count = int(df[feature].isna().sum())

            if missing_count:
                null_counts[feature] += missing_count

        X = df[FEATURES].to_numpy(
            dtype=np.float64,
            copy=True,
        )

        # Check non-finite values.
        for j, feature in enumerate(FEATURES):

            count = int((~np.isfinite(X[:, j])).sum())

            if count:
                nonfinite_counts[feature] += count

        # Count labels.
        for label, count in df["Label"].value_counts().items():

            label_counts[int(label)] += int(count)

        # Count metadata groups.
        grouped = df.groupby(
            ["Label", "Attack_Category", "Source_File"],
            sort=False,
            dropna=False,
        ).size()

        for (label, category, source), count in grouped.items():

            group_counts[
                (int(label), str(category), str(source))
            ] += int(count)

        # Verify finite numerical values.
        if not np.isfinite(X).all():

            raise ValueError(
                f"Non-finite values found in {split}, "
                f"batch {batch_number}."
            )

        # Accumulate scaled statistics.
        scaled_sums += X.sum(axis=0)
        scaled_squared_sums += np.square(X).sum(axis=0)

        numeric_rows += len(X)

        del df, X, grouped

        if batch_number % 25 == 0:

            print(
                f"  Scanned approximately "
                f"{batch_number * BATCH_SIZE:,} records..."
            )

    processed_group_counts[split] = group_counts

    total_missing = sum(null_counts.values())
    total_nonfinite = sum(nonfinite_counts.values())

    checks[f"{split}_No_Missing_Feature_Values"] = bool(
        total_missing == 0
    )

    checks[f"{split}_No_Nonfinite_Feature_Values"] = bool(
        total_nonfinite == 0
    )

    checks[f"{split}_Valid_Label_Values"] = bool(
        set(label_counts.keys()).issubset({0, 1})
    )

    split_results[split]["Label_Counts"] = {
        str(k): int(v) for k, v in label_counts.items()
    }

    split_results[split]["Missing_Feature_Values"] = int(
        total_missing
    )

    split_results[split]["Nonfinite_Feature_Values"] = int(
        total_nonfinite
    )

    print("Labels:", dict(label_counts))
    print("Missing feature values:", total_missing)
    print("Non-finite feature values:", total_nonfinite)

    # Calculate feature means and standard deviations.
    means = scaled_sums / numeric_rows

    variances = (
        scaled_squared_sums / numeric_rows
    ) - np.square(means)

    variances = np.maximum(variances, 0)

    stds = np.sqrt(variances)

    for i, feature in enumerate(FEATURES):

        feature_results.append({
            "Split": split,
            "Feature": feature,
            "Scaled_Mean": float(means[i]),
            "Scaled_Standard_Deviation": float(stds[i]),
        })

    del raw_pf, processed_pf


# ============================================================
# 5. COMPARE RAW AND PROCESSED METADATA
# ============================================================

print("\nSTEP 3: Verifying label, category and source preservation...")

for split in SPLITS:

    raw_path = RAW_DIR / f"{split}.parquet"
    raw_pf = pq.ParquetFile(raw_path)

    raw_groups = Counter()

    for batch in raw_pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=META,
    ):

        df = batch.to_pandas()

        grouped = df.groupby(
            ["Label", "Attack_Category", "Source_File"],
            sort=False,
            dropna=False,
        ).size()

        for (label, category, source), count in grouped.items():

            raw_groups[
                (int(label), str(category), str(source))
            ] += int(count)

        del df, grouped

    metadata_match = bool(
        raw_groups == processed_group_counts[split]
    )

    checks[f"{split}_Metadata_Preserved"] = metadata_match

    print(
        f"{split.title()} metadata preserved: {metadata_match}"
    )

    del raw_pf


# ============================================================
# 6. VERIFY TRAINING LABELS
# ============================================================

print("\nSTEP 4: Verifying training labels...")

train_labels = split_results["train"]["Label_Counts"]

checks["Training_Contains_Only_Benign"] = bool(
    train_labels.get("1", 0) == 0
    and train_labels.get("0", 0) > 0
)

print("Training labels:", train_labels)


# ============================================================
# 7. SAVE FEATURE STATISTICS
# ============================================================

feature_df = pd.DataFrame(feature_results)

feature_df.to_csv(
    REPORT_DIR / "scaled_feature_statistics.csv",
    index=False,
)

print("\nScaled feature statistics saved.")


# ============================================================
# 8. SAVE FINAL VERIFICATION SUMMARY
# ============================================================

total_raw = sum(
    split_results[split]["Raw_Records"]
    for split in SPLITS
)

total_processed = sum(
    split_results[split]["Processed_Records"]
    for split in SPLITS
)

checks["All_Records_Preserved"] = bool(
    total_raw == total_processed
)

checks["All_Processed_Records_Match_Expected"] = bool(
    total_processed == 46_776_700
)

summary = {
    "Experiment": "Experiment B",
    "Raw_Total_Records": int(total_raw),
    "Processed_Total_Records": int(total_processed),
    "Feature_Count": int(len(FEATURES)),
    "Split_Results": split_results,
    "Checks": checks,
    "All_Checks_Passed": bool(all(checks.values())),
    "Parameter_Provenance_Note": (
        "The saved preprocessing summary and parameter report "
        "document training-only fitting. This verification checks "
        "their presence and numerical validity; it does not "
        "independently reconstruct the scaler fitting history."
    ),
}


# ============================================================
# 9. SAVE JSON SAFELY
# ============================================================

def convert_numpy_types(value):

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (Path,)):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable."
    )


summary_path = (
    REPORT_DIR / "experiment_B_preprocessing_verification.json"
)

with open(summary_path, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4,
        default=convert_numpy_types,
    )


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("FINAL EXPERIMENT B PREPROCESSING VERIFICATION")
print("=" * 70)

for name, passed in checks.items():

    print(
        f"{name:55s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("\nTotal raw records:", f"{total_raw:,}")
print("Total processed records:", f"{total_processed:,}")

print("\nAll checks passed:", all(checks.values()))

print("\nReports saved in:")
print(REPORT_DIR)

print("\nJSON summary:")
print(summary_path)

print("\nVerification completed.")
