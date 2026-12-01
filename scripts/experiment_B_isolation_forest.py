
import gc
import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# ============================================================
# EXPERIMENT B: ISOLATION FOREST BASELINE
# Random row-based split
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "experiment_B" / "processed"
RESULT_DIR = ROOT / "results" / "experiment_B" / "isolation_forest_baseline"

TRAIN_FILE = DATA_DIR / "train.parquet"
VAL_FILE = DATA_DIR / "validation.parquet"
TEST_FILE = DATA_DIR / "test.parquet"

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

BATCH_SIZE = 20_000
N_ESTIMATORS = 100
RANDOM_STATE = 42
TARGET_VALIDATION_FPR = 0.01
N_JOBS = 2

# ============================================================
# INITIAL CHECKS
# ============================================================

print("=" * 70)
print("EXPERIMENT B - ISOLATION FOREST BASELINE")
print("=" * 70)

start_time = time.time()

for path in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset not found: {path}")

if RESULT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists:\n{RESULT_DIR}\n"
        "To protect existing results, this script will not overwrite it."
    )

RESULT_DIR.mkdir(parents=True, exist_ok=False)

print(f"Training file: {TRAIN_FILE}")
print(f"Validation file: {VAL_FILE}")
print(f"Test file: {TEST_FILE}")
print(f"Batch size: {BATCH_SIZE:,}")

# ============================================================
# STEP 1: LOAD BENIGN TRAINING DATA
# ============================================================

print("\nSTEP 1: Loading benign training data...")

train_df = pd.read_parquet(
    TRAIN_FILE,
    columns=FEATURES + ["Label"]
)

if not (train_df["Label"] == 0).all():
    raise ValueError("Training data contains attack records.")

X_train = train_df[FEATURES].to_numpy(
    dtype=np.float32,
    copy=True
)

if not np.isfinite(X_train).all():
    raise ValueError("Training data contains non-finite feature values.")

training_records = len(X_train)

print(f"Training records: {training_records:,}")
print(f"Features: {X_train.shape[1]}")

del train_df
gc.collect()

# ============================================================
# STEP 2: TRAIN ISOLATION FOREST
# ============================================================

print("\nSTEP 2: Training Isolation Forest...")

model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples="auto",
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS
)

training_start = time.time()
model.fit(X_train)
training_seconds = time.time() - training_start

print("Training completed.")
print(f"Training time: {training_seconds:.2f} seconds")

MODEL_PATH = RESULT_DIR / "isolation_forest_model.joblib"
joblib.dump(model, MODEL_PATH)

print(f"Model saved: {MODEL_PATH}")

del X_train
gc.collect()

# ============================================================
# STEP 3: VALIDATION SCORING
# ============================================================

print("\nSTEP 3: Scoring validation data...")

val_file = pq.ParquetFile(VAL_FILE)
validation_benign_scores = []
validation_rows = 0

for batch in val_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=FEATURES + ["Label"]
):
    df = batch.to_pandas()

    X = df[FEATURES].to_numpy(
        dtype=np.float32,
        copy=True
    )

    labels = df["Label"].to_numpy(dtype=np.int8)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite validation features detected.")

    scores = -model.decision_function(X)

    validation_benign_scores.append(
        scores[labels == 0].astype(np.float32)
    )

    validation_rows += len(df)

    print(f"Validation processed: {validation_rows:,}")

    del df, X, labels, scores
    gc.collect()

if not validation_benign_scores:
    raise ValueError("No benign validation scores were collected.")

val_benign = np.concatenate(validation_benign_scores)

if len(val_benign) == 0:
    raise ValueError("No benign validation records found.")

# ============================================================
# STEP 4: CALIBRATE THRESHOLD
# ============================================================

print("\nSTEP 4: Calibrating threshold using benign validation data...")

threshold = float(
    np.quantile(
        val_benign,
        1 - TARGET_VALIDATION_FPR
    )
)

validation_benign_fpr = float(
    np.mean(val_benign > threshold)
)

print(f"Target validation FPR: {TARGET_VALIDATION_FPR:.4f}")
print(f"Threshold: {threshold:.8f}")
print(f"Observed validation benign FPR: {validation_benign_fpr:.6f}")
print(f"Benign validation records: {len(val_benign):,}")

del validation_benign_scores, val_benign
gc.collect()

# ============================================================
# STEP 5: PREPARE TEST EVALUATION
# ============================================================

print("\nSTEP 5: Preparing test evaluation...")

test_file = pq.ParquetFile(TEST_FILE)
test_rows_expected = test_file.metadata.num_rows

# Memory-mapped arrays keep large score and label arrays
# outside ordinary Python memory allocations.

scores_path = RESULT_DIR / "temporary_test_scores.dat"
labels_path = RESULT_DIR / "temporary_test_labels.dat"

test_scores = np.memmap(
    scores_path,
    dtype=np.float32,
    mode="w+",
    shape=(test_rows_expected,)
)

y_test = np.memmap(
    labels_path,
    dtype=np.int8,
    mode="w+",
    shape=(test_rows_expected,)
)

score_output_path = RESULT_DIR / "test_anomaly_scores.parquet"

writer = None
test_rows = 0

# Category-wise counters
category_counts = {}

try:
    for batch in test_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + METADATA
    ):
        df = batch.to_pandas()

        X = df[FEATURES].to_numpy(
            dtype=np.float32,
            copy=True
        )

        if not np.isfinite(X).all():
            raise ValueError("Non-finite test features detected.")

        labels = df["Label"].to_numpy(dtype=np.int8)

        scores = -model.decision_function(X)
        predictions = (scores > threshold).astype(np.int8)

        batch_length = len(df)
        end_position = test_rows + batch_length

        if end_position > test_rows_expected:
            raise ValueError("Test row count exceeded Parquet metadata.")

        test_scores[test_rows:end_position] = scores.astype(np.float32)
        y_test[test_rows:end_position] = labels

        output_df = pd.DataFrame({
            "Attack_Category": df["Attack_Category"].astype(str),
            "Label": labels,
            "Source_File": df["Source_File"].astype(str),
            "Anomaly_Score": scores.astype(np.float32),
            "Predicted_Label": predictions
        })

        table = pa.Table.from_pandas(
            output_df,
            preserve_index=False
        )

        if writer is None:
            writer = pq.ParquetWriter(
                score_output_path,
                table.schema,
                compression="zstd"
            )

        writer.write_table(table)

        # Update category-wise counts without loading
        # the complete test results into memory.

        category_values = df["Attack_Category"].astype(str).to_numpy()

        for category in np.unique(category_values):
            mask = category_values == category

            actual = labels[mask]
            predicted = predictions[mask]

            if category not in category_counts:
                category_counts[category] = {
                    "Records": 0,
                    "Benign_Records": 0,
                    "Attack_Records": 0,
                    "True_Positive": 0,
                    "False_Positive": 0,
                    "False_Negative": 0
                }

            counts = category_counts[category]

            counts["Records"] += int(len(actual))
            counts["Benign_Records"] += int((actual == 0).sum())
            counts["Attack_Records"] += int((actual == 1).sum())
            counts["True_Positive"] += int(
                ((actual == 1) & (predicted == 1)).sum()
            )
            counts["False_Positive"] += int(
                ((actual == 0) & (predicted == 1)).sum()
            )
            counts["False_Negative"] += int(
                ((actual == 1) & (predicted == 0)).sum()
            )

        test_rows = end_position

        print(f"Test processed: {test_rows:,} / {test_rows_expected:,}")

        del df, X, labels, scores, predictions
        del output_df, table, category_values
        gc.collect()

finally:
    if writer is not None:
        writer.close()

if test_rows != test_rows_expected:
    raise ValueError(
        f"Test row mismatch: expected {test_rows_expected:,}, "
        f"processed {test_rows:,}"
    )

test_scores.flush()
y_test.flush()

# ============================================================
# STEP 6: CALCULATE TEST METRICS
# ============================================================

print("\nSTEP 6: Calculating test performance metrics...")

# Predictions are generated from the calibrated threshold.

y_pred = (test_scores > threshold).astype(np.int8)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

fpr = fp / (fp + tn) if (fp + tn) else 0.0

print("Calculating ROC-AUC...")
roc_auc = roc_auc_score(y_test, test_scores)

print("Calculating PR-AUC...")
pr_auc = average_precision_score(y_test, test_scores)

accuracy = float(np.mean(y_pred == y_test))

metrics = {
    "Experiment": "Experiment B",
    "Model": "Isolation Forest",
    "Training_Records": int(training_records),
    "Number_of_Features": len(FEATURES),
    "Number_of_Trees": N_ESTIMATORS,
    "Max_Samples": "auto",
    "Random_State": RANDOM_STATE,
    "Batch_Size": BATCH_SIZE,
    "Threshold": float(threshold),
    "Target_Validation_Benign_FPR": TARGET_VALIDATION_FPR,
    "Observed_Validation_Benign_FPR": validation_benign_fpr,
    "Test_Records": int(test_rows),
    "Test_Benign": int(tn + fp),
    "Test_Attack": int(fn + tp),
    "True_Negatives": int(tn),
    "False_Positives": int(fp),
    "False_Negatives": int(fn),
    "True_Positives": int(tp),
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Recall": float(recall),
    "F1_Score": float(f1),
    "False_Positive_Rate": float(fpr),
    "ROC_AUC": float(roc_auc),
    "PR_AUC": float(pr_auc),
    "Training_Time_Seconds": float(training_seconds),
    "Total_Elapsed_Seconds": float(time.time() - start_time)
}

with open(RESULT_DIR / "isolation_forest_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULT_DIR / "isolation_forest_metrics.csv",
    index=False
)

confusion = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual_Benign", "Actual_Attack"],
    columns=["Predicted_Benign", "Predicted_Attack"]
)

confusion.to_csv(RESULT_DIR / "confusion_matrix.csv")

# ============================================================
# STEP 7: CATEGORY-WISE METRICS
# ============================================================

print("\nSTEP 7: Saving category-wise metrics...")

category_results = []

for category, counts in sorted(category_counts.items()):
    tp_category = counts["True_Positive"]
    fp_category = counts["False_Positive"]
    fn_category = counts["False_Negative"]

    category_precision = (
        tp_category / (tp_category + fp_category)
        if (tp_category + fp_category) else 0.0
    )

    category_recall = (
        tp_category / (tp_category + fn_category)
        if (tp_category + fn_category) else 0.0
    )

    category_f1 = (
        2 * category_precision * category_recall
        / (category_precision + category_recall)
        if (category_precision + category_recall) else 0.0
    )

    category_results.append({
        "Attack_Category": category,
        "Records": counts["Records"],
        "Benign_Records": counts["Benign_Records"],
        "Attack_Records": counts["Attack_Records"],
        "True_Positive": tp_category,
        "False_Positive": fp_category,
        "False_Negative": fn_category,
        "Precision": category_precision,
        "Recall": category_recall,
        "F1_Score": category_f1
    })

pd.DataFrame(category_results).to_csv(
    RESULT_DIR / "category_wise_metrics.csv",
    index=False
)

# ============================================================
# STEP 8: SAVE CONFIGURATION
# ============================================================

config = {
    "Experiment": "B",
    "Split_Method": "Random row-based stratified split",
    "Training_Data": str(TRAIN_FILE),
    "Validation_Data": str(VAL_FILE),
    "Test_Data": str(TEST_FILE),
    "Features": FEATURES,
    "Training_Approach": "Benign-only",
    "Model": "Isolation Forest",
    "N_Estimators": N_ESTIMATORS,
    "Max_Samples": "auto",
    "Contamination": "auto",
    "Random_State": RANDOM_STATE,
    "N_Jobs": N_JOBS,
    "Batch_Size": BATCH_SIZE,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Threshold_Method": "99th percentile of benign validation anomaly scores",
    "Prediction_Rule": "Anomaly score > threshold"
}

with open(RESULT_DIR / "experiment_configuration.json", "w") as f:
    json.dump(config, f, indent=4)

# ============================================================
# STEP 9: CLEAN UP TEMPORARY MEMORY-MAPPED FILES
# ============================================================

del y_pred

test_scores.flush()
y_test.flush()

del test_scores, y_test
gc.collect()

os.remove(scores_path)
os.remove(labels_path)

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT B - ISOLATION FOREST COMPLETED")
print("=" * 70)

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved files:")
for path in sorted(RESULT_DIR.iterdir()):
    print(f"  {path.name}")

print(f"\nResults directory: {RESULT_DIR}")
print("=" * 70)

