
import gc
import json
import time
from pathlib import Path

import hnswlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path.cwd()

TRAIN_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/train.parquet"
)

VALIDATION_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/validation.parquet"
)

INDEX_PATH = (
    PROJECT_DIR / "results/experiment_A/lof_baseline/lof_hnsw_index.bin"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_A/lof_tuning"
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

K_CONFIGURATIONS = [10, 20, 30]

MAX_K = max(K_CONFIGURATIONS)

M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 100

NUM_THREADS = 2
RANDOM_STATE = 42

BATCH_SIZE = 10_000
TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK INPUTS AND OUTPUT DIRECTORY
# ============================================================

print("=" * 75)
print("EXPERIMENT A - LOF HYPERPARAMETER TUNING")
print("=" * 75)

for path in [TRAIN_PATH, VALIDATION_PATH, INDEX_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput folder already exists:\n{OUTPUT_DIR}\n"
        "To protect existing results, this script will not overwrite it."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

print("\nTraining file:", TRAIN_PATH)
print("Validation file:", VALIDATION_PATH)
print("Existing HNSW index:", INDEX_PATH)
print("Output directory:", OUTPUT_DIR)

print("\nTest dataset: NOT USED")


# ============================================================
# 3. READ DATASET INFORMATION
# ============================================================

train_file = pq.ParquetFile(TRAIN_PATH)
validation_file = pq.ParquetFile(VALIDATION_PATH)

n_train = train_file.metadata.num_rows
n_validation = validation_file.metadata.num_rows

print("\nTraining records:", f"{n_train:,}")
print("Validation records:", f"{n_validation:,}")
print("Features:", len(FEATURES))


# ============================================================
# 4. LOAD ALL BENIGN TRAINING DATA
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
    raise RuntimeError("Training record count mismatch.")

if not np.all(train_df["Label"].to_numpy() == 0):
    raise ValueError(
        "Training dataset must contain benign records only."
    )

X_train = train_df[FEATURES].to_numpy(dtype=np.float32)

del train_df
gc.collect()

if not np.isfinite(X_train).all():
    raise ValueError("Non-finite training values detected.")

print("All benign training records loaded:", len(X_train))
print("Feature matrix:", X_train.shape)
print("Loading time:", round(time.time() - start, 2), "seconds")


# ============================================================
# 5. LOAD EXISTING HNSW INDEX
# ============================================================

print("\n" + "=" * 75)
print("STEP 2: LOADING EXISTING HNSW INDEX")
print("=" * 75)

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
    raise RuntimeError(
        "HNSW index record count does not match training records."
    )

print("HNSW index loaded successfully.")
print("Indexed records:", index.get_current_count())
print("Distance metric: Euclidean (L2)")
print("HNSW ef_search:", EF_SEARCH)


# ============================================================
# 6. FIND THE FIRST 30 NEIGHBOURS FOR ALL TRAINING RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 3: CALCULATING TRAINING NEIGHBOURS")
print("=" * 75)

# Reuse one neighbour search for all three K configurations.
# K+1 is requested so the query point itself can be removed.

training_neighbour_ids = np.empty(
    (n_train, MAX_K),
    dtype=np.int32
)

training_neighbour_distances = np.empty(
    (n_train, MAX_K),
    dtype=np.float32
)

neighbour_start = time.time()

for start_row in range(0, n_train, BATCH_SIZE):

    end_row = min(start_row + BATCH_SIZE, n_train)

    query_vectors = X_train[start_row:end_row]

    labels, squared_distances = index.knn_query(
        query_vectors,
        k=MAX_K + 1,
        num_threads=NUM_THREADS
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0)
    ).astype(np.float32)

    for local_row in range(end_row - start_row):

        global_id = start_row + local_row

        valid = labels[local_row] != global_id

        selected_ids = labels[local_row][valid][:MAX_K]
        selected_distances = distances[local_row][valid][:MAX_K]

        if len(selected_ids) != MAX_K:
            raise RuntimeError(
                f"Could not find {MAX_K} non-self neighbours "
                f"for training record {global_id}."
            )

        training_neighbour_ids[global_id] = selected_ids
        training_neighbour_distances[global_id] = selected_distances

    if end_row % 100_000 < BATCH_SIZE:
        print(
            f"Training neighbour progress: "
            f"{end_row:,}/{n_train:,}"
        )

    del query_vectors, labels, squared_distances, distances

print(
    "Training neighbour search time:",
    round(time.time() - neighbour_start, 2),
    "seconds"
)


# ============================================================
# 7. FUNCTION: CALCULATE TRAINING LRD FOR A GIVEN K
# ============================================================

def calculate_training_lrd(k):

    print(f"\nCalculating training LRD for K={k}")

    neighbour_ids = training_neighbour_ids[:, :k]
    neighbour_distances = training_neighbour_distances[:, :k]

    # The K-distance of each training point is its distance
    # to its K-th nearest non-self neighbour.
    k_distance = neighbour_distances[:, -1].copy()

    lrd = np.zeros(n_train, dtype=np.float32)

    for start_row in range(0, n_train, BATCH_SIZE):

        end_row = min(start_row + BATCH_SIZE, n_train)

        ids_batch = neighbour_ids[start_row:end_row]
        distances_batch = neighbour_distances[start_row:end_row]

        neighbour_k_distances = k_distance[ids_batch]

        reachability_distances = np.maximum(
            distances_batch,
            neighbour_k_distances
        )

        mean_reachability = np.mean(
            reachability_distances,
            axis=1
        )

        lrd[start_row:end_row] = (
            1.0 / np.maximum(mean_reachability, 1e-12)
        )

        if end_row % 200_000 < BATCH_SIZE:
            print(
                f"  LRD progress: {end_row:,}/{n_train:,}"
            )

        del (
            ids_batch,
            distances_batch,
            neighbour_k_distances,
            reachability_distances,
            mean_reachability
        )

    return k_distance, lrd


# ============================================================
# 8. FUNCTION: CALCULATE LOF SCORES
# ============================================================

def calculate_lof_scores(X_batch, k, k_distance, training_lrd):

    labels, squared_distances = index.knn_query(
        X_batch,
        k=k,
        num_threads=NUM_THREADS
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0)
    ).astype(np.float32)

    neighbour_k_distances = k_distance[labels]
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

    lof_scores = (
        mean_neighbour_lrd /
        np.maximum(query_lrd, 1e-12)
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
# 9. FUNCTION: SCORE ALL VALIDATION RECORDS
# ============================================================

def score_all_validation(k, k_distance, training_lrd):

    score_path = OUTPUT_DIR / f"temporary_scores_k{k}.dat"
    label_path = OUTPUT_DIR / f"temporary_labels_k{k}.dat"

    scores = np.memmap(
        score_path,
        dtype=np.float32,
        mode="w+",
        shape=(n_validation,)
    )

    labels = np.memmap(
        label_path,
        dtype=np.int8,
        mode="w+",
        shape=(n_validation,)
    )

    position = 0

    start_time = time.time()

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

        batch_scores = calculate_lof_scores(
            X_batch,
            k,
            k_distance,
            training_lrd
        )

        end_position = position + len(batch_df)

        scores[position:end_position] = batch_scores
        labels[position:end_position] = y_batch

        position = end_position

        if batch_number % 100 == 0:
            print(
                f"  Validation progress: "
                f"{position:,}/{n_validation:,}"
            )

        del batch_df, X_batch, y_batch, batch_scores

    if position != n_validation:
        raise RuntimeError(
            f"Validation count mismatch: {position} vs {n_validation}"
        )

    scores.flush()
    labels.flush()

    elapsed = time.time() - start_time

    return scores, labels, score_path, label_path, elapsed


# ============================================================
# 10. FUNCTION: THRESHOLD AND VALIDATION METRICS
# ============================================================

def evaluate_validation(scores, labels):

    benign_mask = np.asarray(labels) == 0

    benign_scores = np.asarray(scores[benign_mask])

    if len(benign_scores) == 0:
        raise ValueError("No benign validation records found.")

    threshold = float(
        np.percentile(
            benign_scores,
            (1 - TARGET_VALIDATION_FPR) * 100
        )
    )

    del benign_mask, benign_scores
    gc.collect()

    tp = fp = tn = fn = 0

    for start_row in range(0, n_validation, BATCH_SIZE):

        end_row = min(start_row + BATCH_SIZE, n_validation)

        score_batch = np.asarray(scores[start_row:end_row])
        label_batch = np.asarray(labels[start_row:end_row])

        predictions = (
            score_batch >= threshold
        ).astype(np.int8)

        tp += int(np.sum((predictions == 1) & (label_batch == 1)))
        fp += int(np.sum((predictions == 1) & (label_batch == 0)))
        tn += int(np.sum((predictions == 0) & (label_batch == 0)))
        fn += int(np.sum((predictions == 0) & (label_batch == 1)))

        del score_batch, label_batch, predictions

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / n_validation

    return {
        "Threshold": threshold,
        "Validation_Accuracy": accuracy,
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
# 11. RUN K CONFIGURATIONS
# ============================================================

print("\n" + "=" * 75)
print("STEP 4: RUNNING LOF CONFIGURATIONS")
print("=" * 75)

all_results = []
best_result = None
best_k_distance = None
best_training_lrd = None

overall_start = time.time()

for k in K_CONFIGURATIONS:

    print("\n" + "-" * 75)
    print(f"TESTING LOF WITH K={k}")
    print("-" * 75)

    training_start = time.time()

    k_distance, training_lrd = calculate_training_lrd(k)

    training_density_time = time.time() - training_start

    print(
        "Training density calculation time:",
        round(training_density_time, 2),
        "seconds"
    )

    scores, labels, score_path, label_path, validation_time = (
        score_all_validation(k, k_distance, training_lrd)
    )

    metrics = evaluate_validation(scores, labels)

    result = {
        "Configuration": f"LOF-K{k}",
        "K": k,
        "Training_Records": n_train,
        "Validation_Records": n_validation,
        "Number_of_Features": len(FEATURES),
        "HNSW_M": M,
        "HNSW_EF_Construction": EF_CONSTRUCTION,
        "HNSW_EF_Search": EF_SEARCH,
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Training_Density_Time_Seconds": training_density_time,
        "Validation_Time_Seconds": validation_time,
        **metrics
    }

    all_results.append(result)

    print("\nVALIDATION RESULTS")
    print("K:", k)
    print("Threshold:", metrics["Threshold"])
    print("Accuracy:", round(metrics["Validation_Accuracy"], 6))
    print("Precision:", round(metrics["Validation_Precision"], 6))
    print("Recall:", round(metrics["Validation_Recall"], 6))
    print("F1:", round(metrics["Validation_F1"], 6))
    print("FPR:", round(metrics["Validation_FPR"], 6))

    # Highest validation recall wins.
    # F1 is used as the tie-breaker.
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

        best_k_distance = k_distance.copy()
        best_training_lrd = training_lrd.copy()

        print("\nCurrent best configuration: LOF-K", k)

    # Release validation memory maps.
    del scores, labels
    gc.collect()

    score_path.unlink(missing_ok=True)
    label_path.unlink(missing_ok=True)

    del k_distance, training_lrd
    gc.collect()


# ============================================================
# 12. SAVE TUNING RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 5: SAVING TUNING RESULTS")
print("=" * 75)

results_df = pd.DataFrame(all_results)

results_csv = OUTPUT_DIR / "lof_tuning_results.csv"
results_df.to_csv(results_csv, index=False)

best_k = best_result["K"]

best_k_distance_path = OUTPUT_DIR / "best_k_distance.npy"
best_lrd_path = OUTPUT_DIR / "best_training_lrd.npy"

np.save(best_k_distance_path, best_k_distance)
np.save(best_lrd_path, best_training_lrd)

best_configuration = {
    "Experiment": "A",
    "Algorithm": "HNSW-based Approximate LOF",
    "Selection_Basis": (
        "Highest validation recall; validation F1 used as tie-breaker"
    ),
    "Test_Data_Used_During_Tuning": False,
    "Training_Records": n_train,
    "Validation_Records": n_validation,
    "Features": FEATURES,
    "Selected_K": best_k,
    "Best_Configuration": best_result,
    "HNSW_Settings": {
        "Distance": "l2",
        "M": M,
        "EF_Construction": EF_CONSTRUCTION,
        "EF_Search": EF_SEARCH,
        "Threads": NUM_THREADS,
        "Random_State": RANDOM_STATE
    },
    "Saved_Files": {
        "HNSW_Index": str(INDEX_PATH),
        "K_Distance": str(best_k_distance_path),
        "Training_LRD": str(best_lrd_path)
    }
}

config_path = OUTPUT_DIR / "best_lof_configuration.json"

with open(config_path, "w") as file:
    json.dump(best_configuration, file, indent=4)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT A LOF TUNING COMPLETED")
print("=" * 75)

print("\nTUNING COMPARISON")

print(
    results_df[
        [
            "Configuration",
            "Validation_Recall",
            "Validation_F1",
            "Validation_FPR",
            "Validation_Time_Seconds"
        ]
    ].to_string(index=False)
)

print("\nBEST CONFIGURATION")
print("Selected K:", best_k)
print("Validation recall:", best_result["Validation_Recall"])
print("Validation F1:", best_result["Validation_F1"])
print("Validation FPR:", best_result["Validation_FPR"])
print("Threshold:", best_result["Threshold"])

print("\nSAVED FILES")
print(results_csv)
print(config_path)
print(best_k_distance_path)
print(best_lrd_path)

print(
    "\nTotal elapsed time:",
    round(time.time() - overall_start, 2),
    "seconds"
)

print("\nIMPORTANT:")
print("- All benign training records were used.")
print("- All validation records were processed for every K.")
print("- No sampling was performed.")
print("- Test data was not accessed.")
print("- Existing baseline results were not overwritten.")
print("- HNSW neighbour retrieval remains approximate.")

del (
    X_train,
    index,
    training_neighbour_ids,
    training_neighbour_distances,
    best_k_distance,
    best_training_lrd
)

gc.collect()

print("\nNEXT: Review the three validation configurations.")

