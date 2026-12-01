
import os
import json
import time
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scipy.spatial.distance import cdist
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# ============================================================
# EXPERIMENT A — EXACT BLOCKWISE LOF
# No sampling. All records are processed.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "dataset/processed/stage3/train.parquet"
VALIDATION_FILE = ROOT / "dataset/processed/stage3/validation.parquet"
TEST_FILE = ROOT / "dataset/processed/stage3/test.parquet"

OUTPUT = ROOT / "results/experiment_A/lof_exact"
OUTPUT.mkdir(parents=True, exist_ok=True)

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

K = 10
QUERY_BLOCK = 64
REFERENCE_BLOCK = 8192
PARQUET_BATCH = 10000
EPSILON = 1e-10
TARGET_VALIDATION_FPR = 0.01

RANDOM_SEED = 42

TRAIN_MATRIX_FILE = OUTPUT / "training_features.float32"
TRAIN_NEIGHBOURS_FILE = OUTPUT / "training_neighbour_ids.npy"
TRAIN_DISTANCES_FILE = OUTPUT / "training_neighbour_distances.npy"
TRAIN_KDIST_FILE = OUTPUT / "training_k_distance.npy"
TRAIN_LRD_FILE = OUTPUT / "training_local_reachability_density.npy"

VALIDATION_SCORE_FILE = OUTPUT / "validation_scores.npy"
TEST_SCORE_FILE = OUTPUT / "test_scores.npy"

CONFIG_FILE = OUTPUT / "lof_exact_configuration.json"
METRICS_FILE = OUTPUT / "lof_exact_metrics.json"
CATEGORY_FILE = OUTPUT / "category_wise_metrics.csv"
CONFUSION_FILE = OUTPUT / "confusion_matrix.csv"

# Never overwrite a completed experiment.
if any(p.exists() for p in [
    TRAIN_MATRIX_FILE,
    TRAIN_NEIGHBOURS_FILE,
    TRAIN_DISTANCES_FILE,
    TRAIN_KDIST_FILE,
    TRAIN_LRD_FILE,
    VALIDATION_SCORE_FILE,
    TEST_SCORE_FILE,
    CONFIG_FILE,
    METRICS_FILE,
]):
    raise FileExistsError(
        f"Existing experiment files found in {OUTPUT}. "
        "Use a new output directory rather than overwriting results."
    )


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def parquet_rows(path):
    parquet_file = pq.ParquetFile(path)
    return parquet_file.metadata.num_rows


def create_training_memmap():
    log("Reading training dataset metadata.")

    total_rows = parquet_rows(TRAIN_FILE)
    dimensions = len(FEATURES)

    matrix = np.memmap(
        TRAIN_MATRIX_FILE,
        dtype=np.float32,
        mode="w+",
        shape=(total_rows, dimensions),
    )

    position = 0
    parquet_file = pq.ParquetFile(TRAIN_FILE)

    for batch in parquet_file.iter_batches(
        batch_size=PARQUET_BATCH,
        columns=FEATURES,
    ):
        frame = batch.to_pandas()
        values = frame[FEATURES].to_numpy(dtype=np.float32)

        end = position + len(values)
        matrix[position:end] = values
        position = end

        if position % 100000 < len(values):
            log(f"Training features loaded: {position:,}/{total_rows:,}")

        del frame, values, batch
        gc.collect()

    if position != total_rows:
        raise RuntimeError("Training row count mismatch.")

    matrix.flush()
    log(f"Training feature matrix created: {total_rows:,} rows.")

    return matrix, total_rows


def exact_knn(query, reference, k, self_indices=None):
    """
    Exact blockwise Euclidean KNN.

    Every reference row is examined for every query row.
    No approximate index and no sampling are used.

    Equal-distance ties are resolved by ascending reference row ID.
    """

    n_query = len(query)
    n_reference = len(reference)

    best_distances = np.full(
        (n_query, k),
        np.inf,
        dtype=np.float64,
    )

    best_ids = np.full(
        (n_query, k),
        -1,
        dtype=np.int64,
    )

    reference_ids = np.arange(n_reference, dtype=np.int64)

    for ref_start in range(0, n_reference, REFERENCE_BLOCK):
        ref_end = min(ref_start + REFERENCE_BLOCK, n_reference)

        reference_block = np.asarray(
            reference[ref_start:ref_end],
            dtype=np.float32,
        )

        block_ids = reference_ids[ref_start:ref_end]

        for query_start in range(0, n_query, QUERY_BLOCK):
            query_end = min(query_start + QUERY_BLOCK, n_query)

            query_block = np.asarray(
                query[query_start:query_end],
                dtype=np.float32,
            )

            distances = cdist(
                query_block,
                reference_block,
                metric="euclidean",
            )

            if self_indices is not None:
                current_self = self_indices[query_start:query_end]

                for local_row, self_id in enumerate(current_self):
                    if ref_start <= self_id < ref_end:
                        distances[local_row, self_id - ref_start] = np.inf

            current_distances = best_distances[
                query_start:query_end
            ]
            current_ids = best_ids[query_start:query_end]

            combined_distances = np.concatenate(
                [current_distances, distances],
                axis=1,
            )

            combined_ids = np.concatenate(
                [
                    current_ids,
                    np.broadcast_to(
                        block_ids,
                        (len(query_block), len(block_ids)),
                    ),
                ],
                axis=1,
            )

            # Sort by distance first, then by reference row ID.
            for row in range(len(query_block)):
                order = np.lexsort(
                    (
                        combined_ids[row],
                        combined_distances[row],
                    )
                )[:k]

                current_distances[row] = combined_distances[row, order]
                current_ids[row] = combined_ids[row, order]

            del distances, combined_distances, combined_ids
            del query_block

        del reference_block
        gc.collect()

        log(
            f"Exact reference search progress: "
            f"{ref_end:,}/{n_reference:,}"
        )

    if np.any(best_ids < 0) or np.any(~np.isfinite(best_distances)):
        raise RuntimeError("KNN search produced incomplete neighbours.")

    return best_distances, best_ids


def calculate_training_statistics(matrix, n_train):
    log("Calculating exact training neighbours.")

    neighbour_distances = np.lib.format.open_memmap(
        TRAIN_DISTANCES_FILE,
        mode="w+",
        dtype=np.float64,
        shape=(n_train, K),
    )

    neighbour_ids = np.lib.format.open_memmap(
        TRAIN_NEIGHBOURS_FILE,
        mode="w+",
        dtype=np.int64,
        shape=(n_train, K),
    )

    for start in range(0, n_train, QUERY_BLOCK):
        end = min(start + QUERY_BLOCK, n_train)

        query = matrix[start:end]
        self_ids = np.arange(start, end, dtype=np.int64)

        distances, ids = exact_knn(
            query,
            matrix,
            K,
            self_indices=self_ids,
        )

        neighbour_distances[start:end] = distances
        neighbour_ids[start:end] = ids

        if end % 10000 < QUERY_BLOCK:
            log(f"Training neighbour progress: {end:,}/{n_train:,}")

        del distances, ids
        gc.collect()

    neighbour_distances.flush()
    neighbour_ids.flush()

    log("Calculating training k-distances.")

    k_distance = np.asarray(
        neighbour_distances[:, K - 1],
        dtype=np.float64,
    )

    np.save(TRAIN_KDIST_FILE, k_distance)

    log("Calculating training local reachability densities.")

    lrd = np.zeros(n_train, dtype=np.float64)

    for start in range(0, n_train, QUERY_BLOCK):
        end = min(start + QUERY_BLOCK, n_train)

        ids = np.asarray(neighbour_ids[start:end])
        distances = np.asarray(neighbour_distances[start:end])

        neighbour_kdistances = k_distance[ids]

        reachability = np.maximum(
            distances,
            neighbour_kdistances,
        )

        mean_reachability = np.mean(reachability, axis=1)

        lrd[start:end] = 1.0 / (
            mean_reachability + EPSILON
        )

        del ids, distances, neighbour_kdistances
        del reachability, mean_reachability
        gc.collect()

    np.save(TRAIN_LRD_FILE, lrd)

    log("Training LOF statistics saved.")

    return k_distance, lrd


def score_queries(
    query,
    reference,
    training_kdist,
    training_lrd,
):
    distances, ids = exact_knn(
        query,
        reference,
        K,
    )

    neighbour_kdistances = training_kdist[ids]
    neighbour_lrd = training_lrd[ids]

    reachability = np.maximum(
        distances,
        neighbour_kdistances,
    )

    query_lrd = 1.0 / (
        np.mean(reachability, axis=1) + EPSILON
    )

    lof_scores = (
        np.mean(neighbour_lrd, axis=1) / query_lrd
    )

    del distances, ids
    del neighbour_kdistances, neighbour_lrd
    del reachability, query_lrd

    return lof_scores


def score_parquet_file(
    input_file,
    output_score_file,
    matrix,
    training_kdist,
    training_lrd,
    collect_benign=False,
):
    total_rows = parquet_rows(input_file)

    scores_memmap = np.lib.format.open_memmap(
        output_score_file,
        mode="w+",
        dtype=np.float64,
        shape=(total_rows,),
    )

    benign_scores = []
    labels_all = []
    scores_all = []
    categories_all = []

    parquet_file = pq.ParquetFile(input_file)
    position = 0

    for batch in parquet_file.iter_batches(
        batch_size=PARQUET_BATCH,
        columns=FEATURES + ["Label", "Attack_Category"],
    ):
        frame = batch.to_pandas()

        values = frame[FEATURES].to_numpy(dtype=np.float32)
        labels = frame["Label"].to_numpy(dtype=np.int8)
        categories = frame["Attack_Category"].astype(str).to_numpy()

        batch_scores = score_queries(
            values,
            matrix,
            training_kdist,
            training_lrd,
        )

        end = position + len(batch_scores)
        scores_memmap[position:end] = batch_scores

        labels_all.append(labels)
        scores_all.append(batch_scores)
        categories_all.append(categories)

        if collect_benign:
            benign_scores.extend(
                batch_scores[labels == 0].tolist()
            )

        position = end

        log(
            f"{input_file.name}: "
            f"{position:,}/{total_rows:,} records scored."
        )

        del frame, values, labels, categories
        del batch_scores, batch
        gc.collect()

    if position != total_rows:
        raise RuntimeError("Scoring row count mismatch.")

    scores_memmap.flush()

    return (
        np.concatenate(labels_all),
        np.concatenate(scores_all),
        np.concatenate(categories_all),
        np.asarray(benign_scores, dtype=np.float64),
    )


def main():
    start_time = time.time()

    log("Starting Experiment A exact LOF.")

    matrix, n_train = create_training_memmap()

    log(f"Training records: {n_train:,}")

    training_kdist, training_lrd = calculate_training_statistics(
        matrix,
        n_train,
    )

    log("Scoring complete validation dataset.")

    (
        validation_labels,
        validation_scores,
        validation_categories,
        benign_validation_scores,
    ) = score_parquet_file(
        VALIDATION_FILE,
        VALIDATION_SCORE_FILE,
        matrix,
        training_kdist,
        training_lrd,
        collect_benign=True,
    )

    if len(benign_validation_scores) == 0:
        raise RuntimeError("No benign validation records found.")

    threshold = float(
        np.quantile(
            benign_validation_scores,
            1.0 - TARGET_VALIDATION_FPR,
            method="linear",
        )
    )

    validation_predictions = (
        validation_scores >= threshold
    ).astype(np.int8)

    validation_fpr = float(
        np.mean(
            validation_predictions[validation_labels == 0]
        )
    )

    log(f"Validation threshold: {threshold}")
    log(f"Validation benign FPR: {validation_fpr:.8f}")

    log("Scoring complete test dataset.")

    (
        test_labels,
        test_scores,
        test_categories,
        _,
    ) = score_parquet_file(
        TEST_FILE,
        TEST_SCORE_FILE,
        matrix,
        training_kdist,
        training_lrd,
        collect_benign=False,
    )

    test_predictions = (
        test_scores >= threshold
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        test_labels,
        test_predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "Experiment": "A",
        "Algorithm": "Exact blockwise LOF",
        "K": K,
        "Training_Records": int(n_train),
        "Validation_Records": int(len(validation_labels)),
        "Test_Records": int(len(test_labels)),
        "Threshold": threshold,
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Actual_Validation_FPR": validation_fpr,
        "Accuracy": float(accuracy_score(test_labels, test_predictions)),
        "Precision": float(
            precision_score(test_labels, test_predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(test_labels, test_predictions, zero_division=0)
        ),
        "F1_Score": float(
            f1_score(test_labels, test_predictions, zero_division=0)
        ),
        "FPR": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "ROC_AUC": float(roc_auc_score(test_labels, test_scores)),
        "PR_AUC": float(average_precision_score(test_labels, test_scores)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Epsilon": EPSILON,
        "Distance_Metric": "Euclidean",
        "Neighbour_Search": "Exact blockwise exhaustive search",
        "Tie_Breaking": "Distance then training row index",
        "Sampling": False,
        "Elapsed_Seconds": float(time.time() - start_time),
    }

    with open(METRICS_FILE, "w") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual_Benign", "Actual_Attack"],
        columns=["Predicted_Benign", "Predicted_Attack"],
    ).to_csv(CONFUSION_FILE)

    category_rows = []

    for category in sorted(np.unique(test_categories)):
        mask = test_categories == category

        category_rows.append({
            "Attack_Category": category,
            "Records": int(mask.sum()),
            "Detected": int(test_predictions[mask].sum()),
            "Recall": float(
                np.mean(test_predictions[mask] == test_labels[mask])
            ),
            "Attack_Detection_Rate": float(
                np.mean(test_predictions[mask] == 1)
            ),
        })

    pd.DataFrame(category_rows).to_csv(
        CATEGORY_FILE,
        index=False,
    )

    config = {
        "Experiment": "A",
        "Algorithm": "Exact blockwise LOF",
        "Features": FEATURES,
        "K": K,
        "Query_Block": QUERY_BLOCK,
        "Reference_Block": REFERENCE_BLOCK,
        "Parquet_Batch": PARQUET_BATCH,
        "Distance": "Euclidean",
        "Epsilon": EPSILON,
        "Threshold_Calibration": (
            "99th percentile of benign validation anomaly scores"
        ),
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "All_Training_Records_Used": True,
        "All_Validation_Records_Used": True,
        "All_Test_Records_Used": True,
        "Sampling": False,
        "Approximate_Neighbour_Search": False,
        "Tie_Breaking": "Distance then training row index",
    }

    with open(CONFIG_FILE, "w") as file:
        json.dump(config, file, indent=4)

    log("EXPERIMENT A EXACT LOF COMPLETED.")
    log(json.dumps(metrics, indent=4))
    log(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

