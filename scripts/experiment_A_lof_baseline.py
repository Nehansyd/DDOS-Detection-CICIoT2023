
import gc
import json
import time
from pathlib import Path

import hnswlib
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path.cwd()

TRAIN_PATH = PROJECT_DIR / "dataset/processed/stage3/train.parquet"
VALIDATION_PATH = PROJECT_DIR / "dataset/processed/stage3/validation.parquet"
TEST_PATH = PROJECT_DIR / "dataset/processed/stage3/test.parquet"

OUTPUT_DIR = PROJECT_DIR / "results/experiment_A/lof_baseline"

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

METADATA_COLUMNS = ["Attack_Category", "Label", "Source_File"]

K = 20
M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 100
NUM_THREADS = 2
RANDOM_STATE = 42

BATCH_SIZE = 10_000
TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK FILES AND OUTPUT DIRECTORY
# ============================================================

print("=" * 75)
print("EXPERIMENT A - HNSW-BASED APPROXIMATE LOF")
print("=" * 75)

for path in [TRAIN_PATH, VALIDATION_PATH, TEST_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset not found: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output folder already exists:\n{OUTPUT_DIR}\n"
        "This script will not overwrite existing results."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

print("\nTraining:", TRAIN_PATH)
print("Validation:", VALIDATION_PATH)
print("Test:", TEST_PATH)
print("Output:", OUTPUT_DIR)


# ============================================================
# 3. READ DATASET SIZES
# ============================================================

train_file = pq.ParquetFile(TRAIN_PATH)
validation_file = pq.ParquetFile(VALIDATION_PATH)
test_file = pq.ParquetFile(TEST_PATH)

n_train = train_file.metadata.num_rows
n_validation = validation_file.metadata.num_rows
n_test = test_file.metadata.num_rows

print("\nDataset sizes")
print("Training:", f"{n_train:,}")
print("Validation:", f"{n_validation:,}")
print("Test:", f"{n_test:,}")
print("Features:", len(FEATURES))


# ============================================================
# 4. LOAD ALL BENIGN TRAINING RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 1: LOADING TRAINING DATA")
print("=" * 75)

start = time.time()

train_df = pd.read_parquet(
    TRAIN_PATH,
    columns=FEATURES + ["Label"]
)

if len(train_df) != n_train:
    raise RuntimeError("Training record count does not match.")

if not np.all(train_df["Label"].to_numpy() == 0):
    raise ValueError(
        "Training data must contain benign records only."
    )

X_train = train_df[FEATURES].to_numpy(dtype=np.float32)

del train_df
gc.collect()

if not np.isfinite(X_train).all():
    raise ValueError("Non-finite training feature values detected.")

print("Loaded all benign training records:", len(X_train))
print("Feature matrix shape:", X_train.shape)
print("Loading time:", round(time.time() - start, 2), "seconds")


# ============================================================
# 5. BUILD HNSW INDEX
# ============================================================

print("\n" + "=" * 75)
print("STEP 2: BUILDING HNSW INDEX")
print("=" * 75)

index = hnswlib.Index(
    space="l2",
    dim=len(FEATURES)
)

index.init_index(
    max_elements=n_train,
    ef_construction=EF_CONSTRUCTION,
    M=M,
    random_seed=RANDOM_STATE
)

index.set_num_threads(NUM_THREADS)

build_start = time.time()

index.add_items(
    X_train,
    np.arange(n_train, dtype=np.int32)
)

index.set_ef(EF_SEARCH)

print("All training records inserted into HNSW.")
print("Index build time:", round(time.time() - build_start, 2), "seconds")


# ============================================================
# 6. CALCULATE TRAINING NEIGHBOURS
# ============================================================

print("\n" + "=" * 75)
print("STEP 3: CALCULATING TRAINING NEIGHBOURS")
print("=" * 75)

neighbour_ids_path = OUTPUT_DIR / "training_neighbour_ids.npy"
neighbour_ids = np.lib.format.open_memmap(
    neighbour_ids_path,
    mode="w+",
    dtype=np.int32,
    shape=(n_train, K)
)

training_k_distance = np.zeros(n_train, dtype=np.float32)

train_neighbour_start = time.time()

for start_row in range(0, n_train, BATCH_SIZE):

    end_row = min(start_row + BATCH_SIZE, n_train)

    query_vectors = X_train[start_row:end_row]

    # Ask for K+1 because the query point itself should be excluded.
    labels, squared_distances = index.knn_query(
        query_vectors,
        k=K + 1,
        num_threads=NUM_THREADS
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0)
    ).astype(np.float32)

    for local_row in range(end_row - start_row):

        global_id = start_row + local_row

        valid = labels[local_row] != global_id

        selected_ids = labels[local_row][valid][:K]
        selected_distances = distances[local_row][valid][:K]

        if len(selected_ids) != K:
            raise RuntimeError(
                f"Could not find {K} non-self neighbours "
                f"for training record {global_id}."
            )

        neighbour_ids[global_id] = selected_ids
        training_k_distance[global_id] = selected_distances[-1]

    if end_row % 100_000 < BATCH_SIZE:
        print(f"Processed training neighbours: {end_row:,}/{n_train:,}")

    del query_vectors, labels, squared_distances, distances
    gc.collect()

neighbour_ids.flush()

print(
    "Training neighbour calculation time:",
    round(time.time() - train_neighbour_start, 2),
    "seconds"
)


# ============================================================
# 7. CALCULATE TRAINING LOCAL REACHABILITY DENSITY
# ============================================================

print("\n" + "=" * 75)
print("STEP 4: CALCULATING TRAINING LOCAL REACHABILITY DENSITY")
print("=" * 75)

training_lrd = np.zeros(n_train, dtype=np.float32)

lrd_start = time.time()

for start_row in range(0, n_train, BATCH_SIZE):

    end_row = min(start_row + BATCH_SIZE, n_train)

    ids_batch = np.asarray(
        neighbour_ids[start_row:end_row]
    )

    query_batch = X_train[start_row:end_row]

    neighbour_vectors = X_train[ids_batch]

    differences = (
        neighbour_vectors -
        query_batch[:, np.newaxis, :]
    )

    distances = np.sqrt(
        np.sum(differences * differences, axis=2)
    ).astype(np.float32)

    neighbour_k_distances = training_k_distance[ids_batch]

    reachability_distances = np.maximum(
        distances,
        neighbour_k_distances
    )

    mean_reachability = np.mean(
        reachability_distances,
        axis=1
    )

    training_lrd[start_row:end_row] = (
        1.0 / np.maximum(mean_reachability, 1e-12)
    )

    if end_row % 100_000 < BATCH_SIZE:
        print(f"Processed training densities: {end_row:,}/{n_train:,}")

    del (
        ids_batch,
        query_batch,
        neighbour_vectors,
        differences,
        distances,
        neighbour_k_distances,
        reachability_distances,
        mean_reachability
    )

    gc.collect()

print(
    "Training density calculation time:",
    round(time.time() - lrd_start, 2),
    "seconds"
)

np.save(
    OUTPUT_DIR / "training_k_distance.npy",
    training_k_distance
)

np.save(
    OUTPUT_DIR / "training_local_reachability_density.npy",
    training_lrd
)

del X_train
gc.collect()


# ============================================================
# 8. SAVE HNSW INDEX
# ============================================================

index_path = OUTPUT_DIR / "lof_hnsw_index.bin"
index.save_index(str(index_path))

print("\nHNSW index saved:", index_path)


# ============================================================
# 9. FUNCTION: SCORE VALIDATION OR TEST DATA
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


# ============================================================
# 10. SCORE ALL VALIDATION RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 5: SCORING ALL VALIDATION RECORDS")
print("=" * 75)

validation_scores_path = OUTPUT_DIR / "validation_scores.dat"
validation_labels_path = OUTPUT_DIR / "validation_labels.dat"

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

    batch_df = batch.to_pandas()

    X_batch = batch_df[FEATURES].to_numpy(dtype=np.float32)
    y_batch = batch_df["Label"].to_numpy(dtype=np.int8)

    batch_scores = calculate_lof_scores(X_batch)

    end_position = position + len(batch_df)

    validation_scores[position:end_position] = batch_scores
    validation_labels[position:end_position] = y_batch

    position = end_position

    if batch_number % 100 == 0:
        print(
            f"Validation progress: "
            f"{position:,}/{n_validation:,}"
        )

    del batch_df, X_batch, y_batch, batch_scores
    gc.collect()

if position != n_validation:
    raise RuntimeError(
        f"Validation count mismatch: {position} vs {n_validation}"
    )

validation_scores.flush()
validation_labels.flush()

print(
    "Validation scoring time:",
    round(time.time() - validation_start, 2),
    "seconds"
)


# ============================================================
# 11. CALIBRATE THRESHOLD USING BENIGN VALIDATION RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 6: CALIBRATING VALIDATION THRESHOLD")
print("=" * 75)

benign_mask = np.asarray(validation_labels) == 0

benign_validation_scores = np.asarray(
    validation_scores[benign_mask]
)

if len(benign_validation_scores) == 0:
    raise ValueError("No benign validation records found.")

threshold = float(
    np.percentile(
        benign_validation_scores,
        (1 - TARGET_VALIDATION_FPR) * 100
    )
)

print("Benign validation records:", len(benign_validation_scores))
print("Target validation FPR:", TARGET_VALIDATION_FPR)
print("Calibrated LOF threshold:", threshold)

del benign_mask, benign_validation_scores
gc.collect()


# ============================================================
# 12. VALIDATION METRICS
# ============================================================

tp = fp = tn = fn = 0

for start_row in range(0, n_validation, BATCH_SIZE):

    end_row = min(start_row + BATCH_SIZE, n_validation)

    scores = np.asarray(validation_scores[start_row:end_row])
    labels = np.asarray(validation_labels[start_row:end_row])

    predictions = (scores >= threshold).astype(np.int8)

    tp += int(np.sum((predictions == 1) & (labels == 1)))
    fp += int(np.sum((predictions == 1) & (labels == 0)))
    tn += int(np.sum((predictions == 0) & (labels == 0)))
    fn += int(np.sum((predictions == 0) & (labels == 1)))

precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0.0
)
fpr = fp / (fp + tn) if fp + tn else 0.0
accuracy = (tp + tn) / n_validation

validation_metrics = {
    "Validation_Records": n_validation,
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "FPR": fpr,
    "TP": tp,
    "FP": fp,
    "TN": tn,
    "FN": fn
}

print("\nVALIDATION METRICS")
for key, value in validation_metrics.items():
    print(f"{key}: {value}")


# ============================================================
# 13. RELEASE VALIDATION SCORE FILES
# ============================================================

del validation_scores, validation_labels
gc.collect()

validation_scores_path.unlink(missing_ok=True)
validation_labels_path.unlink(missing_ok=True)


# ============================================================
# 14. SCORE ALL TEST RECORDS AND SAVE RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 7: TESTING ON ALL TEST RECORDS")
print("=" * 75)

test_output_path = OUTPUT_DIR / "test_lof_scores.parquet"

writer = None
position = 0

test_tp = test_fp = test_tn = test_fn = 0

category_counts = {}

test_start = time.time()

for batch_number, batch in enumerate(
    test_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=METADATA_COLUMNS + FEATURES
    ),
    start=1
):

    batch_df = batch.to_pandas()

    X_batch = batch_df[FEATURES].to_numpy(dtype=np.float32)

    y_batch = batch_df["Label"].to_numpy(dtype=np.int8)

    batch_scores = calculate_lof_scores(X_batch)

    predictions = (batch_scores >= threshold).astype(np.int8)

    test_tp += int(np.sum((predictions == 1) & (y_batch == 1)))
    test_fp += int(np.sum((predictions == 1) & (y_batch == 0)))
    test_tn += int(np.sum((predictions == 0) & (y_batch == 0)))
    test_fn += int(np.sum((predictions == 0) & (y_batch == 1)))

    # Aggregate category-wise counts.
    categories = batch_df["Attack_Category"].astype(str).to_numpy()

    for category in np.unique(categories):

        mask = categories == category

        if category not in category_counts:
            category_counts[category] = {
                "Total": 0,
                "Correctly_Detected": 0,
                "Missed": 0
            }

        category_counts[category]["Total"] += int(mask.sum())

        if category != "Benign_Final":
            category_counts[category]["Correctly_Detected"] += int(
                np.sum((predictions == 1) & (y_batch == 1) & mask)
            )

            category_counts[category]["Missed"] += int(
                np.sum((predictions == 0) & (y_batch == 1) & mask)
            )

    output_df = batch_df[METADATA_COLUMNS].copy()
    output_df["LOF_Score"] = batch_scores
    output_df["Predicted_Label"] = predictions

    output_table = pa.Table.from_pandas(
        output_df,
        preserve_index=False
    )

    if writer is None:
        writer = pq.ParquetWriter(
            test_output_path,
            output_table.schema,
            compression="snappy"
        )

    writer.write_table(output_table)

    position += len(batch_df)

    if batch_number % 100 == 0:
        print(
            f"Test progress: {position:,}/{n_test:,}"
        )

    del (
        batch_df,
        X_batch,
        y_batch,
        batch_scores,
        predictions,
        categories,
        output_df,
        output_table
    )

    gc.collect()

if writer is not None:
    writer.close()

if position != n_test:
    raise RuntimeError(
        f"Test count mismatch: {position} vs {n_test}"
    )

test_time = time.time() - test_start

print("\nAll test records processed:", position)
print("Test scoring time:", round(test_time, 2), "seconds")


# ============================================================
# 15. TEST METRICS
# ============================================================

test_precision = (
    test_tp / (test_tp + test_fp)
    if test_tp + test_fp else 0.0
)

test_recall = (
    test_tp / (test_tp + test_fn)
    if test_tp + test_fn else 0.0
)

test_f1 = (
    2 * test_precision * test_recall /
    (test_precision + test_recall)
    if test_precision + test_recall else 0.0
)

test_fpr = (
    test_fp / (test_fp + test_tn)
    if test_fp + test_tn else 0.0
)

test_accuracy = (
    (test_tp + test_tn) / n_test
)

test_metrics = {
    "Experiment": "A",
    "Algorithm": "HNSW-based Approximate LOF",
    "Test_Records": n_test,
    "Training_Records": n_train,
    "Features": len(FEATURES),
    "K": K,
    "Threshold": threshold,
    "Accuracy": test_accuracy,
    "Precision": test_precision,
    "Recall": test_recall,
    "F1": test_f1,
    "FPR": test_fpr,
    "TP": test_tp,
    "FP": test_fp,
    "TN": test_tn,
    "FN": test_fn,
    "Test_Time_Seconds": test_time
}

print("\n" + "=" * 75)
print("FINAL TEST METRICS")
print("=" * 75)

for key, value in test_metrics.items():
    print(f"{key}: {value}")


# ============================================================
# 16. SAVE METRICS AND CATEGORY RESULTS
# ============================================================

pd.DataFrame([test_metrics]).to_csv(
    OUTPUT_DIR / "lof_metrics.csv",
    index=False
)

pd.DataFrame(
    [
        {"Actual": "Benign", "Predicted": "Benign", "Count": test_tn},
        {"Actual": "Benign", "Predicted": "Attack", "Count": test_fp},
        {"Actual": "Attack", "Predicted": "Benign", "Count": test_fn},
        {"Actual": "Attack", "Predicted": "Attack", "Count": test_tp}
    ]
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv",
    index=False
)

category_rows = []

for category, values in category_counts.items():

    if category == "Benign_Final":
        continue

    total = values["Total"]
    detected = values["Correctly_Detected"]
    missed = values["Missed"]

    category_rows.append({
        "Attack_Category": category,
        "Total_Records": total,
        "Correctly_Detected": detected,
        "Missed": missed,
        "Recall_Percentage": (
            detected / total * 100 if total else 0.0
        )
    })

pd.DataFrame(category_rows).sort_values(
    "Recall_Percentage"
).to_csv(
    OUTPUT_DIR / "category_wise_metrics.csv",
    index=False
)


# ============================================================
# 17. SAVE CONFIGURATION
# ============================================================

configuration = {
    "Experiment": "A",
    "Algorithm": "HNSW-based Approximate LOF",
    "Methodology": (
        "Approximate nearest-neighbour search using HNSW. "
        "All benign training records are indexed. "
        "All validation and test records are processed."
    ),
    "Training_Records": n_train,
    "Validation_Records": n_validation,
    "Test_Records": n_test,
    "Features": FEATURES,
    "Number_of_Features": len(FEATURES),
    "K": K,
    "Distance_Space": "l2",
    "HNSW_M": M,
    "HNSW_EF_Construction": EF_CONSTRUCTION,
    "HNSW_EF_Search": EF_SEARCH,
    "Threads": NUM_THREADS,
    "Random_State": RANDOM_STATE,
    "Batch_Size": BATCH_SIZE,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Threshold": threshold,
    "Validation_Metrics": validation_metrics,
    "Test_Metrics": test_metrics
}

with open(
    OUTPUT_DIR / "lof_configuration.json",
    "w"
) as file:
    json.dump(configuration, file, indent=4)


# ============================================================
# 18. CLEANUP AND COMPLETION
# ============================================================

del index, neighbour_ids, training_k_distance, training_lrd
gc.collect()

print("\n" + "=" * 75)
print("EXPERIMENT A LOF BASELINE COMPLETED")
print("=" * 75)

print("\nSaved files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(path.name)

print("\nIMPORTANT:")
print("- All training records were used.")
print("- All validation records were processed.")
print("- All test records were processed.")
print("- No sampling was performed.")
print("- Test data was not used for threshold calibration.")
print("- HNSW nearest-neighbour retrieval is approximate.")
print("- Existing experiment outputs were not overwritten.")

