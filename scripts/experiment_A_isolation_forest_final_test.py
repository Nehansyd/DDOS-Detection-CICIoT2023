
import json
import time
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_DIR / "dataset/processed/stage3/train.parquet"
)

VALIDATION_FILE = (
    PROJECT_DIR / "dataset/processed/stage3/validation.parquet"
)

TEST_FILE = (
    PROJECT_DIR / "dataset/processed/stage3/test.parquet"
)

MODEL_FILE = (
    PROJECT_DIR
    / "results/experiment_A/isolation_forest_tuning/"
    / "best_isolation_forest_model.joblib"
)

CONFIG_FILE = (
    PROJECT_DIR
    / "results/experiment_A/isolation_forest_tuning/"
    / "best_configuration.json"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results/experiment_A/isolation_forest_final_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

BATCH_SIZE = 20000
TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK FILES
# ============================================================

print("=" * 75)
print("EXPERIMENT A - TUNED ISOLATION FOREST FINAL TEST")
print("=" * 75)

required_files = [
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE,
    MODEL_FILE,
    CONFIG_FILE
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

train_file = pq.ParquetFile(TRAIN_FILE)
validation_file = pq.ParquetFile(VALIDATION_FILE)
test_file = pq.ParquetFile(TEST_FILE)

train_rows = train_file.metadata.num_rows
validation_rows = validation_file.metadata.num_rows
test_rows = test_file.metadata.num_rows

print(f"\nTraining records:   {train_rows:,}")
print(f"Validation records: {validation_rows:,}")
print(f"Test records:       {test_rows:,}")

print("\nLoading selected Isolation Forest model...")

model = joblib.load(MODEL_FILE)

with open(CONFIG_FILE, "r") as file:
    selected_configuration = json.load(file)

print("Model loaded successfully.")
print("Selected configuration:")
print(json.dumps(selected_configuration, indent=4))


# ============================================================
# 3. VALIDATE DATASET COLUMNS
# ============================================================

required_columns = (
    FEATURES + ["Label", "Attack_Category", "Source_File"]
)

for parquet_file, file_name in [
    (train_file, "Training"),
    (validation_file, "Validation"),
    (test_file, "Test")
]:

    available_columns = parquet_file.schema.names

    missing_columns = [
        column for column in required_columns
        if column not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_name} dataset is missing columns: "
            f"{missing_columns}"
        )


# ============================================================
# 4. HELPER FUNCTION
# ============================================================

def prepare_features(batch):

    frame = batch.to_pandas()

    X = frame[FEATURES].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite feature values detected."
        )

    return frame, X


def get_anomaly_scores(X):
    """
    Isolation Forest decision_function:
    Lower values indicate more anomalous records.

    Negating the decision function makes higher values
    correspond to more anomalous records.
    """

    return -model.decision_function(X)


# ============================================================
# 5. CALIBRATE THRESHOLD USING BENIGN VALIDATION RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 1 - VALIDATION THRESHOLD CALIBRATION")
print("=" * 75)

validation_start = time.time()

benign_validation_scores = []

validation_processed = 0
validation_benign_count = 0

for batch in validation_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=required_columns
):

    frame, X = prepare_features(batch)

    labels = frame["Label"].to_numpy()

    scores = get_anomaly_scores(X)

    benign_scores = scores[labels == 0]

    if len(benign_scores) > 0:

        benign_validation_scores.append(
            benign_scores.astype(np.float32)
        )

        validation_benign_count += len(benign_scores)

    validation_processed += len(X)

    if validation_processed % 1000000 < BATCH_SIZE:
        print(
            f"Validation processed: "
            f"{validation_processed:,}/{validation_rows:,}"
        )

    del frame, X, labels
    del scores, benign_scores, batch

if validation_processed != validation_rows:
    raise RuntimeError(
        "Validation record count mismatch."
    )

if validation_benign_count == 0:
    raise RuntimeError(
        "No benign validation records found."
    )

benign_validation_scores = np.concatenate(
    benign_validation_scores
)

threshold = float(
    np.percentile(
        benign_validation_scores,
        100 * (1 - TARGET_VALIDATION_FPR)
    )
)

validation_fpr = float(
    np.mean(benign_validation_scores > threshold)
)

validation_time = time.time() - validation_start

print("\nTHRESHOLD CALIBRATION RESULTS")

print(
    f"Benign validation records: "
    f"{validation_benign_count:,}"
)

print(f"Target validation FPR: {TARGET_VALIDATION_FPR:.4%}")
print(f"Actual validation FPR: {validation_fpr:.6%}")
print(f"Selected threshold: {threshold:.12f}")
print(f"Validation scoring time: {validation_time:.2f} seconds")

del benign_validation_scores
gc.collect()


# ============================================================
# 6. PREPARE DISK-BACKED ARRAYS FOR TEST METRICS
# ============================================================

print("\n" + "=" * 75)
print("STEP 2 - FINAL TEST EVALUATION")
print("=" * 75)

scores_path = OUTPUT_DIR / "temporary_test_scores.dat"
labels_path = OUTPUT_DIR / "temporary_test_labels.dat"

test_scores = np.memmap(
    scores_path,
    dtype="float32",
    mode="w+",
    shape=(test_rows,)
)

test_labels = np.memmap(
    labels_path,
    dtype="uint8",
    mode="w+",
    shape=(test_rows,)
)

test_predictions = np.memmap(
    OUTPUT_DIR / "temporary_test_predictions.dat",
    dtype="uint8",
    mode="w+",
    shape=(test_rows,)
)

test_scores_path = (
    OUTPUT_DIR / "test_anomaly_scores.parquet"
)

if test_scores_path.exists():
    raise FileExistsError(
        f"Output already exists: {test_scores_path}. "
        "Rename or move it before rerunning to avoid overwriting."
    )

parquet_writer = None

position = 0
test_start = time.time()

category_counts = {}


# ============================================================
# 7. SCORE ALL TEST RECORDS
# ============================================================

print("\nScoring every test record...")

for batch in test_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=required_columns
):

    frame, X = prepare_features(batch)

    labels = frame["Label"].to_numpy(
        dtype=np.uint8
    )

    scores = get_anomaly_scores(X)

    predictions = (
        scores > threshold
    ).astype(np.uint8)

    batch_length = len(X)

    end_position = position + batch_length

    test_scores[position:end_position] = scores
    test_labels[position:end_position] = labels
    test_predictions[position:end_position] = predictions

    # --------------------------------------------------------
    # CATEGORY-WISE COUNTS
    # --------------------------------------------------------

    category_frame = pd.DataFrame({
        "Attack_Category": frame["Attack_Category"].astype(str),
        "Label": labels,
        "Prediction": predictions
    })

    grouped = category_frame.groupby(
        ["Attack_Category", "Label"]
    )["Prediction"].agg(
        Total="count",
        Detected="sum"
    )

    for (category, label), row in grouped.iterrows():

        key = (category, int(label))

        if key not in category_counts:
            category_counts[key] = {
                "Total": 0,
                "Detected": 0
            }

        category_counts[key]["Total"] += int(row["Total"])
        category_counts[key]["Detected"] += int(row["Detected"])

    # --------------------------------------------------------
    # SAVE BATCH SCORES
    # --------------------------------------------------------

    output_frame = pd.DataFrame({
        "Attack_Category": frame["Attack_Category"].astype(str),
        "Label": labels,
        "Source_File": frame["Source_File"].astype(str),
        "Anomaly_Score": scores.astype(np.float32),
        "Predicted_Label": predictions
    })

    output_table = pa.Table.from_pandas(
        output_frame,
        preserve_index=False
    )

    if parquet_writer is None:
        parquet_writer = pq.ParquetWriter(
            test_scores_path,
            output_table.schema,
            compression="snappy"
        )

    parquet_writer.write_table(output_table)

    position = end_position

    if position % 1000000 < BATCH_SIZE:
        print(
            f"Test processed: {position:,}/{test_rows:,}"
        )

    del frame, X, labels, scores, predictions
    del category_frame, grouped
    del output_frame, output_table, batch

if parquet_writer is not None:
    parquet_writer.close()

test_scores.flush()
test_labels.flush()
test_predictions.flush()

if position != test_rows:
    raise RuntimeError(
        f"Test record count mismatch: "
        f"{position:,} processed, {test_rows:,} expected."
    )

test_time = time.time() - test_start

print("\nAll test records processed.")
print(f"Test scoring time: {test_time:.2f} seconds")


# ============================================================
# 8. CALCULATE FINAL TEST METRICS
# ============================================================

print("\n" + "=" * 75)
print("STEP 3 - FINAL TEST METRICS")
print("=" * 75)

y_true = np.asarray(test_labels)
y_pred = np.asarray(test_predictions)
y_score = np.asarray(test_scores)

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_true, y_score
)

pr_auc = average_precision_score(
    y_true, y_score
)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

metrics = {
    "Experiment": "A",
    "Algorithm": "Tuned Isolation Forest",
    "Number_of_Trees": 200,
    "Max_Samples": 1.0,
    "Threshold": threshold,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Actual_Validation_FPR": validation_fpr,
    "Training_Records": train_rows,
    "Validation_Records": validation_rows,
    "Test_Records": test_rows,
    "Test_Benign_Records": int(np.sum(y_true == 0)),
    "Test_Attack_Records": int(np.sum(y_true == 1)),
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Recall": float(recall),
    "F1_Score": float(f1),
    "FPR": float(fpr),
    "ROC_AUC": float(roc_auc),
    "PR_AUC": float(pr_auc),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
    "Validation_Time_Seconds": validation_time,
    "Test_Time_Seconds": test_time
}


# ============================================================
# 9. CATEGORY-WISE METRICS
# ============================================================

category_results = []

for (category, label), counts in category_counts.items():

    total = counts["Total"]
    detected = counts["Detected"]

    missed = total - detected

    category_recall = (
        detected / total
        if total > 0 else 0.0
    )

    category_results.append({
        "Attack_Category": category,
        "Label": label,
        "Total_Records": total,
        "Detected_Records": detected,
        "Missed_Records": missed,
        "Detection_Rate": category_recall
    })

category_df = pd.DataFrame(category_results)

category_df = category_df.sort_values(
    by=["Label", "Detection_Rate"],
    ascending=[True, True]
)

category_df.to_csv(
    OUTPUT_DIR / "category_wise_metrics.csv",
    index=False
)


# ============================================================
# 10. SAVE CONFUSION MATRIX
# ============================================================

confusion_df = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual_Benign", "Actual_Attack"],
    columns=["Predicted_Benign", "Predicted_Attack"]
)

confusion_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# ============================================================
# 11. SAVE FINAL METRICS AND CONFIGURATION
# ============================================================

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    OUTPUT_DIR / "isolation_forest_final_metrics.csv",
    index=False
)

with open(
    OUTPUT_DIR / "isolation_forest_final_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

configuration = {
    "Experiment": "A",
    "Algorithm": "Isolation Forest",
    "Selected_Model_File": str(MODEL_FILE),
    "Selected_Configuration": selected_configuration,
    "Threshold_Calibration": (
        "99th percentile of benign validation anomaly scores"
    ),
    "Threshold": threshold,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Actual_Validation_FPR": validation_fpr,
    "Test_Data_Used_For_Tuning": False,
    "Sampling_Performed": False,
    "All_Training_Records_Processed": True,
    "All_Validation_Records_Processed": True,
    "All_Test_Records_Processed": True,
    "Batch_Size": BATCH_SIZE
}

with open(
    OUTPUT_DIR / "experiment_configuration.json",
    "w"
) as file:

    json.dump(configuration, file, indent=4)


# ============================================================
# 12. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT A ISOLATION FOREST FINAL TEST COMPLETED")
print("=" * 75)

print("\nFINAL TEST METRICS")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nCONFUSION MATRIX")

print(confusion_df)

print("\nCATEGORY-WISE DETECTION")

print(category_df.to_string(index=False))

print("\nSAVED FILES")

for file_path in sorted(OUTPUT_DIR.iterdir()):
    if file_path.is_file():
        print(file_path)

# ------------------------------------------------------------
# CLEAN UP MEMORY-MAPPED ARRAYS
# ------------------------------------------------------------

del y_true, y_pred, y_score
del test_scores, test_labels, test_predictions

gc.collect()

# Temporary memory-mapped files are removed after metrics
# have been calculated and saved.

for temporary_file in [
    scores_path,
    labels_path,
    OUTPUT_DIR / "temporary_test_predictions.dat"
]:

    if temporary_file.exists():
        temporary_file.unlink()

print("\nTemporary evaluation files cleaned up.")

print("\n" + "=" * 75)
print("EVALUATION FINISHED SUCCESSFULLY")
print("=" * 75)

