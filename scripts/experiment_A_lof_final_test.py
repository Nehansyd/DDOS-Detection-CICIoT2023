
import gc
import json
import time
from pathlib import Path

import hnswlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/train.parquet"
)
VALIDATION_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/validation.parquet"
)
TEST_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/test.parquet"
)

INDEX_PATH = (
    PROJECT_DIR
    / "results/experiment_A/lof_baseline/lof_hnsw_index.bin"
)

K_DISTANCE_PATH = (
    PROJECT_DIR
    / "results/experiment_A/lof_tuning/best_k_distance.npy"
)

TRAINING_LRD_PATH = (
    PROJECT_DIR
    / "results/experiment_A/lof_tuning/best_training_lrd.npy"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results/experiment_A/lof_final_test"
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

METADATA_COLUMNS = [
    "Attack_Category",
    "Label",
    "Source_File"
]

K = 10
EF_SEARCH = 100
NUM_THREADS = 2
BATCH_SIZE = 10000

TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK FILES AND OUTPUT DIRECTORY
# ============================================================

print("=" * 75)
print("EXPERIMENT A - TUNED HNSW-BASED APPROXIMATE LOF")
print("=" * 75)

required_paths = [
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    INDEX_PATH,
    K_DISTANCE_PATH,
    TRAINING_LRD_PATH
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists:\n{OUTPUT_DIR}\n"
        "This script will not overwrite previous results."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

train_file = pq.ParquetFile(TRAIN_PATH)
validation_file = pq.ParquetFile(VALIDATION_PATH)
test_file = pq.ParquetFile(TEST_PATH)

n_train = train_file.metadata.num_rows
n_validation = validation_file.metadata.num_rows
n_test = test_file.metadata.num_rows

print("\nDataset sizes")
print(f"Training:   {n_train:,}")
print(f"Validation: {n_validation:,}")
print(f"Test:       {n_test:,}")
print(f"Features:   {len(FEATURES)}")
print(f"K:          {K}")


# ============================================================
# 3. LOAD TUNED TRAINING STATISTICS
# ============================================================

print("\nLoading tuned K=10 training statistics...")

training_k_distance = np.load(
    K_DISTANCE_PATH,
    mmap_mode="r"
)

training_lrd = np.load(
    TRAINING_LRD_PATH,
    mmap_mode="r"
)

if len(training_k_distance) != n_train:
    raise ValueError(
        "K-distance array size does not match training records."
    )

if len(training_lrd) != n_train:
    raise ValueError(
        "Training LRD array size does not match training records."
    )

if not np.isfinite(training_k_distance).all():
    raise ValueError("Non-finite values in training K-distance.")

if not np.isfinite(training_lrd).all():
    raise ValueError("Non-finite values in training LRD.")

print("K-distance array loaded:", training_k_distance.shape)
print("Training LRD array loaded:", training_lrd.shape)


# ============================================================
# 4. LOAD EXISTING HNSW INDEX
# ============================================================

print("\nLoading existing HNSW index...")

index = hnswlib.Index(
    space="l2",
    dim=len(FEATURES)
)

index.load_index(
    str(INDEX_PATH),
    max_elements=n_train
)

index.set_num_threads(NUM_THREADS)
index.set_ef(EF_SEARCH)

if index.get_current_count() != n_train:
    raise ValueError(
        "HNSW index record count does not match training records."
    )

print("HNSW index loaded successfully.")
print("Indexed training records:", index.get_current_count())


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def calculate_lof_scores(X_batch):

    labels, squared_distances = index.knn_query(
        X_batch,
        k=K,
        num_threads=NUM_THREADS
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0)
    ).astype(np.float32)

    neighbour_k_distances = training_k_distance[labels]
    neighbour_lrd = training_lrd[labels]

    reachability_distances = np.maximum(
        distances,
        neighbour_k_distances
    )

    mean_reachability = np.mean(
        reachability_distances,
        axis=1
    )

    query_lrd = 1.0 / np.maximum(
        mean_reachability,
        1e-12
    )

    mean_neighbour_lrd = np.mean(
        neighbour_lrd,
        axis=1
    )

    lof_scores = mean_neighbour_lrd / np.maximum(
        query_lrd,
        1e-12
    )

    del (
        labels,
        squared_distances,
        distances,
        neighbour_k_distances,
        neighbour_lrd,
        reachability_distances,
        mean_reachability,
        query_lrd,
        mean_neighbour_lrd
    )

    return lof_scores.astype(np.float32)


def prepare_batch(batch):

    frame = batch.to_pandas()

    X = frame[FEATURES].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite feature values detected."
        )

    return frame, X


def calculate_binary_metrics(tp, fp, tn, fn):

    total = tp + fp + tn + fn

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn else 0.0
    )

    accuracy = (
        (tp + tn) / total
        if total else 0.0
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "FPR": fpr,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)
    }


# ============================================================
# 6. SCORE ALL VALIDATION RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 1 - SCORING ALL VALIDATION RECORDS")
print("=" * 75)

validation_scores_path = (
    OUTPUT_DIR / "temporary_validation_scores.dat"
)

validation_labels_path = (
    OUTPUT_DIR / "temporary_validation_labels.dat"
)

validation_scores = np.memmap(
    validation_scores_path,
    dtype=np.float32,
    mode="w+",
    shape=(n_validation,)
)

validation_labels = np.memmap(
    validation_labels_path,
    dtype=np.int8,
    mode="w+",
    shape=(n_validation,)
)

position = 0
validation_start = time.time()

for batch_number, batch in enumerate(
    validation_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label"]
    ),
    start=1
):

    frame, X = prepare_batch(batch)

    labels = frame["Label"].to_numpy(
        dtype=np.int8
    )

    scores = calculate_lof_scores(X)

    end_position = position + len(X)

    validation_scores[position:end_position] = scores
    validation_labels[position:end_position] = labels

    position = end_position

    if batch_number % 100 == 0:
        print(
            f"Validation progress: "
            f"{position:,}/{n_validation:,}"
        )

    del frame, X, labels, scores, batch
    gc.collect()

if position != n_validation:
    raise RuntimeError(
        f"Validation count mismatch: "
        f"{position:,} vs {n_validation:,}"
    )

validation_scores.flush()
validation_labels.flush()

validation_scoring_time = time.time() - validation_start

print("\nAll validation records scored.")
print(
    "Validation scoring time:",
    round(validation_scoring_time, 2),
    "seconds"
)


# ============================================================
# 7. CALIBRATE THRESHOLD USING BENIGN VALIDATION RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 2 - VALIDATION THRESHOLD CALIBRATION")
print("=" * 75)

benign_mask = (
    np.asarray(validation_labels) == 0
)

benign_validation_scores = np.asarray(
    validation_scores[benign_mask]
)

if len(benign_validation_scores) == 0:
    raise ValueError(
        "No benign validation records found."
    )

threshold = float(
    np.percentile(
        benign_validation_scores,
        (1 - TARGET_VALIDATION_FPR) * 100
    )
)

actual_validation_fpr = float(
    np.mean(
        benign_validation_scores >= threshold
    )
)

print("Benign validation records:", len(benign_validation_scores))
print("Target validation FPR:", TARGET_VALIDATION_FPR)
print("Actual validation FPR:", actual_validation_fpr)
print("Calibrated threshold:", threshold)

del benign_mask, benign_validation_scores
gc.collect()


# ============================================================
# 8. CALCULATE VALIDATION METRICS
# ============================================================

print("\nCalculating validation metrics...")

validation_tp = 0
validation_fp = 0
validation_tn = 0
validation_fn = 0

for start_row in range(
    0, n_validation, BATCH_SIZE
):

    end_row = min(
        start_row + BATCH_SIZE,
        n_validation
    )

    scores = np.asarray(
        validation_scores[start_row:end_row]
    )

    labels = np.asarray(
        validation_labels[start_row:end_row]
    )

    predictions = (
        scores >= threshold
    )

    validation_tp += int(
        np.sum(predictions & (labels == 1))
    )

    validation_fp += int(
        np.sum(predictions & (labels == 0))
    )

    validation_tn += int(
        np.sum((~predictions) & (labels == 0))
    )

    validation_fn += int(
        np.sum((~predictions) & (labels == 1))
    )

    del scores, labels, predictions

validation_metrics = calculate_binary_metrics(
    validation_tp,
    validation_fp,
    validation_tn,
    validation_fn
)

print("\nVALIDATION METRICS")

for key, value in validation_metrics.items():
    print(f"{key}: {value}")

# Release validation memory maps before test scoring.

del validation_scores, validation_labels
gc.collect()

validation_scores_path.unlink(missing_ok=True)
validation_labels_path.unlink(missing_ok=True)


# ============================================================
# 9. PREPARE TEST OUTPUTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 3 - FINAL TEST EVALUATION")
print("=" * 75)

test_output_path = (
    OUTPUT_DIR / "test_lof_scores.parquet"
)

if test_output_path.exists():
    raise FileExistsError(
        f"Output already exists: {test_output_path}"
    )

test_scores_path = (
    OUTPUT_DIR / "temporary_test_scores.dat"
)

test_labels_path = (
    OUTPUT_DIR / "temporary_test_labels.dat"
)

test_predictions_path = (
    OUTPUT_DIR / "temporary_test_predictions.dat"
)

test_scores = np.memmap(
    test_scores_path,
    dtype=np.float32,
    mode="w+",
    shape=(n_test,)
)

test_labels = np.memmap(
    test_labels_path,
    dtype=np.int8,
    mode="w+",
    shape=(n_test,)
)

test_predictions = np.memmap(
    test_predictions_path,
    dtype=np.int8,
    mode="w+",
    shape=(n_test,)
)

writer = None
position = 0

category_counts = {}

test_start = time.time()


# ============================================================
# 10. SCORE ALL TEST RECORDS
# ============================================================

print("\nScoring all test records...")

for batch_number, batch in enumerate(
    test_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=METADATA_COLUMNS + FEATURES
    ),
    start=1
):

    frame, X = prepare_batch(batch)

    labels = frame["Label"].to_numpy(
        dtype=np.int8
    )

    scores = calculate_lof_scores(X)

    predictions = (
        scores >= threshold
    ).astype(np.int8)

    end_position = position + len(X)

    test_scores[position:end_position] = scores
    test_labels[position:end_position] = labels
    test_predictions[position:end_position] = predictions

    # --------------------------------------------------------
    # CATEGORY-WISE COUNTS
    # --------------------------------------------------------

    categories = (
        frame["Attack_Category"].astype(str).to_numpy()
    )

    for category in np.unique(categories):

        mask = categories == category

        if category not in category_counts:
            category_counts[category] = {
                "Total": 0,
                "Detected": 0,
                "Missed": 0
            }

        category_counts[category]["Total"] += int(
            np.sum(mask)
        )

        if category != "Benign_Final":

            detected = int(
                np.sum(
                    (predictions == 1)
                    & (labels == 1)
                    & mask
                )
            )

            missed = int(
                np.sum(
                    (predictions == 0)
                    & (labels == 1)
                    & mask
                )
            )

            category_counts[category]["Detected"] += detected
            category_counts[category]["Missed"] += missed

    # --------------------------------------------------------
    # SAVE BATCH SCORES
    # --------------------------------------------------------

    output_frame = frame[METADATA_COLUMNS].copy()

    output_frame["LOF_Score"] = scores
    output_frame["Predicted_Label"] = predictions

    output_table = pa.Table.from_pandas(
        output_frame,
        preserve_index=False
    )

    if writer is None:

        writer = pq.ParquetWriter(
            test_output_path,
            output_table.schema,
            compression="snappy"
        )

    writer.write_table(output_table)

    position = end_position

    if batch_number % 100 == 0:
        print(
            f"Test progress: {position:,}/{n_test:,}"
        )

    del (
        frame,
        X,
        labels,
        scores,
        predictions,
        categories,
        output_frame,
        output_table,
        batch
    )

    gc.collect()

if writer is not None:
    writer.close()

if position != n_test:
    raise RuntimeError(
        f"Test record count mismatch: "
        f"{position:,} vs {n_test:,}"
    )

test_scoring_time = time.time() - test_start

test_scores.flush()
test_labels.flush()
test_predictions.flush()

print("\nAll test records processed:", position)
print(
    "Test scoring time:",
    round(test_scoring_time, 2),
    "seconds"
)


# ============================================================
# 11. CALCULATE FINAL TEST CLASSIFICATION METRICS
# ============================================================

print("\n" + "=" * 75)
print("STEP 4 - FINAL TEST METRICS")
print("=" * 75)

test_tp = 0
test_fp = 0
test_tn = 0
test_fn = 0

for start_row in range(0, n_test, BATCH_SIZE):

    end_row = min(
        start_row + BATCH_SIZE,
        n_test
    )

    labels = np.asarray(
        test_labels[start_row:end_row]
    )

    predictions = np.asarray(
        test_predictions[start_row:end_row]
    )

    test_tp += int(
        np.sum((predictions == 1) & (labels == 1))
    )

    test_fp += int(
        np.sum((predictions == 1) & (labels == 0))
    )

    test_tn += int(
        np.sum((predictions == 0) & (labels == 0))
    )

    test_fn += int(
        np.sum((predictions == 0) & (labels == 1))
    )

    del labels, predictions

test_metrics = calculate_binary_metrics(
    test_tp,
    test_fp,
    test_tn,
    test_fn
)


# ============================================================
# 12. CALCULATE ROC-AUC AND PR-AUC
# ============================================================

print("\nCalculating ROC-AUC and PR-AUC...")
print(
    "These exact metrics may take additional time "
    "and memory on an 8 GB Mac."
)

auc_start = time.time()

roc_auc = roc_auc_score(
    test_labels,
    test_scores
)

pr_auc = average_precision_score(
    test_labels,
    test_scores
)

auc_time = time.time() - auc_start

test_metrics.update({
    "Experiment": "A",
    "Algorithm": "HNSW-based Approximate LOF",
    "K": K,
    "Features": len(FEATURES),
    "Threshold": threshold,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Actual_Validation_FPR": actual_validation_fpr,
    "Training_Records": n_train,
    "Validation_Records": n_validation,
    "Test_Records": n_test,
    "Test_Benign_Records": int(test_tn + test_fp),
    "Test_Attack_Records": int(test_tp + test_fn),
    "ROC_AUC": float(roc_auc),
    "PR_AUC": float(pr_auc),
    "Validation_Scoring_Time_Seconds": validation_scoring_time,
    "Test_Scoring_Time_Seconds": test_scoring_time,
    "AUC_Calculation_Time_Seconds": auc_time
})


# ============================================================
# 13. CATEGORY-WISE METRICS
# ============================================================

category_rows = []

for category, values in category_counts.items():

    if category == "Benign_Final":
        continue

    total = values["Total"]
    detected = values["Detected"]
    missed = values["Missed"]

    category_rows.append({
        "Attack_Category": category,
        "Total_Records": total,
        "Detected_Records": detected,
        "Missed_Records": missed,
        "Detection_Rate": (
            detected / total if total else 0.0
        ),
        "Detection_Rate_Percentage": (
            detected / total * 100 if total else 0.0
        )
    })

category_df = pd.DataFrame(category_rows)

category_df = category_df.sort_values(
    "Detection_Rate",
    ascending=True
)

category_df.to_csv(
    OUTPUT_DIR / "category_wise_metrics.csv",
    index=False
)


# ============================================================
# 14. SAVE CONFUSION MATRIX
# ============================================================

confusion_df = pd.DataFrame(
    [
        {
            "Actual": "Benign",
            "Predicted": "Benign",
            "Count": test_tn
        },
        {
            "Actual": "Benign",
            "Predicted": "Attack",
            "Count": test_fp
        },
        {
            "Actual": "Attack",
            "Predicted": "Benign",
            "Count": test_fn
        },
        {
            "Actual": "Attack",
            "Predicted": "Attack",
            "Count": test_tp
        }
    ]
)

confusion_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv",
    index=False
)


# ============================================================
# 15. SAVE FINAL METRICS AND CONFIGURATION
# ============================================================

pd.DataFrame(
    [test_metrics]
).to_csv(
    OUTPUT_DIR / "lof_final_metrics.csv",
    index=False
)

with open(
    OUTPUT_DIR / "lof_final_metrics.json",
    "w"
) as file:

    json.dump(
        test_metrics,
        file,
        indent=4
    )

configuration = {
    "Experiment": "A",
    "Algorithm": "HNSW-based Approximate LOF",
    "Methodology": (
        "Approximate nearest-neighbour search using HNSW. "
        "All benign training records are indexed. "
        "K=10 tuned training statistics are used. "
        "All validation and test records are processed."
    ),
    "Training_Records": n_train,
    "Validation_Records": n_validation,
    "Test_Records": n_test,
    "Features": FEATURES,
    "Number_of_Features": len(FEATURES),
    "K": K,
    "Distance_Space": "l2",
    "HNSW_EF_Search": EF_SEARCH,
    "Threads": NUM_THREADS,
    "Batch_Size": BATCH_SIZE,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Threshold": threshold,
    "Validation_Metrics": validation_metrics,
    "Test_Metrics": test_metrics,
    "Test_Data_Used_For_Tuning": False,
    "Sampling_Performed": False,
    "All_Training_Records_Used": True,
    "All_Validation_Records_Processed": True,
    "All_Test_Records_Processed": True
}

with open(
    OUTPUT_DIR / "lof_configuration.json",
    "w"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ============================================================
# 16. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT A - TUNED LOF FINAL TEST COMPLETED")
print("=" * 75)

print("\nFINAL TEST METRICS")

for key, value in test_metrics.items():
    print(f"{key}: {value}")

print("\nCONFUSION MATRIX")
print(confusion_df.to_string(index=False))

print("\nCATEGORY-WISE DETECTION")
print(category_df.to_string(index=False))

print("\nSAVED FILES")

for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print(path.name)


# ============================================================
# 17. CLEANUP
# ============================================================

del (
    test_scores,
    test_labels,
    test_predictions,
    training_k_distance,
    training_lrd,
    index
)

gc.collect()

for path in [
    test_scores_path,
    test_labels_path,
    test_predictions_path
]:

    if path.exists():
        path.unlink()

print("\nTemporary evaluation files cleaned up.")

print("\nIMPORTANT:")
print("- K=10 tuned LOF configuration was used.")
print("- Existing HNSW index was reused.")
print("- All training records are represented in the index.")
print("- All validation records were processed.")
print("- All test records were processed.")
print("- No sampling was performed.")
print("- Test data was not used for threshold calibration.")
print("- HNSW neighbour retrieval is approximate.")
print("- Previous experiment results were not overwritten.")

print("\n" + "=" * 75)
print("EVALUATION FINISHED SUCCESSFULLY")
print("=" * 75)

