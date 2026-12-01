
import json
import time
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.ensemble import IsolationForest


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path.cwd()

TRAIN_PATH = (
    PROJECT_DIR / "dataset/experiment_B/processed/train.parquet"
)

VALIDATION_PATH = (
    PROJECT_DIR / "dataset/experiment_B/processed/validation.parquet"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_B/isolation_forest_tuning"
)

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

LABEL_COLUMN = "Label"

TREE_CONFIGURATIONS = [100, 200, 300]

BATCH_SIZE = 20_000
TARGET_VALIDATION_FPR = 0.01

RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# 2. CHECK INPUTS AND OUTPUT DIRECTORY
# ============================================================

print("=" * 75)
print("EXPERIMENT B - ISOLATION FOREST HYPERPARAMETER TUNING")
print("=" * 75)

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not VALIDATION_PATH.exists():
    raise FileNotFoundError(
        f"Validation file not found: {VALIDATION_PATH}"
    )

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput folder already exists:\n{OUTPUT_DIR}\n"
        "To protect previous results, this script will not overwrite it."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

print("\nTraining file:", TRAIN_PATH)
print("Validation file:", VALIDATION_PATH)
print("Output folder:", OUTPUT_DIR)
print("Test dataset: NOT USED")


# ============================================================
# 3. LOAD COMPLETE BENIGN TRAINING DATA
# ============================================================

print("\n" + "=" * 75)
print("STEP 1: LOADING TRAINING DATA")
print("=" * 75)

start_time = time.time()

train_table = pq.read_table(
    TRAIN_PATH,
    columns=FEATURES + [LABEL_COLUMN]
)

train_df = train_table.to_pandas()

train_labels = train_df[LABEL_COLUMN].to_numpy()

if not np.all(train_labels == 0):
    raise ValueError(
        "Training data contains attack records. "
        "Isolation Forest training must use benign records only."
    )

X_train = train_df[FEATURES].to_numpy(dtype=np.float32)

del train_table, train_df, train_labels
gc.collect()

print("Training records:", len(X_train))
print("Number of features:", X_train.shape[1])
print("Training data contains benign records only.")
print("Training data loading time:", round(time.time() - start_time, 2), "seconds")


# ============================================================
# 4. VALIDATION DATA INFORMATION
# ============================================================

validation_file = pq.ParquetFile(VALIDATION_PATH)

validation_records = validation_file.metadata.num_rows

print("\nValidation records:", validation_records)
print("Validation will be processed in batches of", BATCH_SIZE)


# ============================================================
# 5. FUNCTION: SCORE ALL VALIDATION RECORDS
# ============================================================

def score_validation(model, score_path, label_path):

    scores = np.memmap(
        score_path,
        dtype=np.float32,
        mode="w+",
        shape=(validation_records,)
    )

    labels = np.memmap(
        label_path,
        dtype=np.int8,
        mode="w+",
        shape=(validation_records,)
    )

    position = 0

    for batch_number, batch in enumerate(
        validation_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=FEATURES + [LABEL_COLUMN]
        ),
        start=1
    ):

        batch_df = batch.to_pandas()

        X_batch = batch_df[FEATURES].to_numpy(
            dtype=np.float32
        )

        y_batch = batch_df[LABEL_COLUMN].to_numpy(
            dtype=np.int8
        )

        # Higher anomaly score means more anomalous.
        batch_scores = -model.decision_function(X_batch)

        end_position = position + len(batch_df)

        scores[position:end_position] = batch_scores
        labels[position:end_position] = y_batch

        position = end_position

        if batch_number % 100 == 0:
            print(
                f"  Validation progress: "
                f"{position:,} / {validation_records:,}"
            )

        del batch_df, X_batch, y_batch, batch_scores
        gc.collect()

    if position != validation_records:
        raise RuntimeError(
            f"Expected {validation_records:,} validation records, "
            f"but processed {position:,}."
        )

    scores.flush()
    labels.flush()

    return scores, labels


# ============================================================
# 6. FUNCTION: CALIBRATE THRESHOLD AND CALCULATE METRICS
# ============================================================

def calculate_validation_metrics(scores, labels):

    benign_scores = np.asarray(scores[labels == 0])

    if len(benign_scores) == 0:
        raise ValueError("No benign validation records found.")

    threshold = float(
        np.percentile(
            benign_scores,
            (1 - TARGET_VALIDATION_FPR) * 100
        )
    )

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for start in range(0, validation_records, BATCH_SIZE):

        end = min(start + BATCH_SIZE, validation_records)

        batch_scores = np.asarray(scores[start:end])
        batch_labels = np.asarray(labels[start:end])

        predictions = (batch_scores >= threshold).astype(np.int8)

        tp += int(np.sum((predictions == 1) & (batch_labels == 1)))
        fp += int(np.sum((predictions == 1) & (batch_labels == 0)))
        tn += int(np.sum((predictions == 0) & (batch_labels == 0)))
        fn += int(np.sum((predictions == 0) & (batch_labels == 1)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "Threshold": threshold,
        "Validation_Accuracy": (tp + tn) / validation_records,
        "Validation_Precision": precision,
        "Validation_Recall": recall,
        "Validation_F1": f1,
        "Validation_FPR": fpr,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


# ============================================================
# 7. RUN THREE CONFIGURATIONS
# ============================================================

print("\n" + "=" * 75)
print("STEP 2: RUNNING HYPERPARAMETER CONFIGURATIONS")
print("=" * 75)

all_results = []
best_model = None
best_result = None

overall_start = time.time()

for tree_count in TREE_CONFIGURATIONS:

    print("\n" + "-" * 75)
    print(f"TESTING ISOLATION FOREST: {tree_count} TREES")
    print("-" * 75)

    model = IsolationForest(
        n_estimators=tree_count,
        max_samples=1.0,
        max_features=1.0,
        contamination="auto",
        bootstrap=False,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

    fit_start = time.time()

    model.fit(X_train)

    training_time = time.time() - fit_start

    print("Model training completed.")
    print("Training time:", round(training_time, 2), "seconds")

    score_path = OUTPUT_DIR / f"temporary_scores_{tree_count}.dat"
    label_path = OUTPUT_DIR / f"temporary_labels_{tree_count}.dat"

    validation_start = time.time()

    scores, labels = score_validation(
        model,
        score_path,
        label_path
    )

    metrics = calculate_validation_metrics(scores, labels)

    validation_time = time.time() - validation_start

    result = {
        "Configuration": f"IF-{tree_count}",
        "N_Estimators": tree_count,
        "Max_Samples": 1.0,
        "Max_Features": 1.0,
        "Contamination": "auto",
        "Bootstrap": False,
        "Random_State": RANDOM_STATE,
        "N_Jobs": N_JOBS,
        "Training_Records": len(X_train),
        "Validation_Records": validation_records,
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Training_Time_Seconds": training_time,
        "Validation_Time_Seconds": validation_time,
        **metrics
    }

    all_results.append(result)

    print("\nVALIDATION RESULTS")
    print("Threshold:", metrics["Threshold"])
    print("Accuracy:", round(metrics["Validation_Accuracy"], 6))
    print("Precision:", round(metrics["Validation_Precision"], 6))
    print("Recall:", round(metrics["Validation_Recall"], 6))
    print("F1-score:", round(metrics["Validation_F1"], 6))
    print("False Positive Rate:", round(metrics["Validation_FPR"], 6))

    # Select using validation recall; F1 is the tie-breaker.
    is_better = (
        best_result is None
        or metrics["Validation_Recall"] > best_result["Validation_Recall"]
        or (
            metrics["Validation_Recall"] == best_result["Validation_Recall"]
            and metrics["Validation_F1"] > best_result["Validation_F1"]
        )
    )

    if is_better:

        best_result = result.copy()
        best_model = model

        print("\nCurrent best configuration:", f"IF-{tree_count}")

    # Release validation memory maps before next configuration.
    del scores, labels
    gc.collect()

    score_path.unlink(missing_ok=True)
    label_path.unlink(missing_ok=True)

    if model is not best_model:
        del model

    gc.collect()


# ============================================================
# 8. SAVE TUNING RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 3: SAVING RESULTS")
print("=" * 75)

results_df = pd.DataFrame(all_results)

results_csv = OUTPUT_DIR / "tuning_results.csv"
results_df.to_csv(results_csv, index=False)

best_model_path = OUTPUT_DIR / "best_isolation_forest_model.joblib"

joblib.dump(best_model, best_model_path, compress=3)

best_configuration = {
    "Experiment": "Experiment B",
    "Algorithm": "Isolation Forest",
    "Selection_Basis": (
        "Highest validation recall; validation F1 used as tie-breaker"
    ),
    "Test_Data_Used_During_Tuning": False,
    "Training_Records": len(X_train),
    "Validation_Records": validation_records,
    "Features": FEATURES,
    "Best_Configuration": best_result
}

config_path = OUTPUT_DIR / "best_configuration.json"

with open(config_path, "w") as file:
    json.dump(best_configuration, file, indent=4)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT B ISOLATION FOREST TUNING COMPLETED")
print("=" * 75)

print("\nTUNING COMPARISON")
print(
    results_df[
        [
            "Configuration",
            "Validation_Recall",
            "Validation_F1",
            "Validation_FPR",
            "Training_Time_Seconds"
        ]
    ].to_string(index=False)
)

print("\nBEST CONFIGURATION")
print("Configuration:", best_result["Configuration"])
print("Trees:", best_result["N_Estimators"])
print("Validation Recall:", best_result["Validation_Recall"])
print("Validation F1:", best_result["Validation_F1"])
print("Validation FPR:", best_result["Validation_FPR"])

print("\nSAVED FILES")
print(results_csv)
print(best_model_path)
print(config_path)

print("\nTotal elapsed time:", round(time.time() - overall_start, 2), "seconds")

print("\nIMPORTANT:")
print("- All benign training records were used.")
print("- All validation records were processed.")
print("- Every tree used max_samples=1.0.")
print("- The test dataset was not accessed.")
print("- Previous experiment results were not overwritten.")

del X_train, best_model
gc.collect()

print("\nNEXT: Review the tuning results before proceeding.")

