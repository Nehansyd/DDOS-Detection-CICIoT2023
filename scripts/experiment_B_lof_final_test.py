
import json
import gc
from pathlib import Path

import hnswlib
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
    confusion_matrix,
)

# ============================================================
# EXPERIMENT B — APPROXIMATE LOF FINAL TEST
# Selected configuration: K = 20
# HNSW-based approximate nearest-neighbour search.
# All validation and test records are processed.
# No retraining and no sampling.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "dataset/experiment_B/processed/train.parquet"
VALIDATION_FILE = ROOT / "dataset/experiment_B/processed/validation.parquet"
TEST_FILE = ROOT / "dataset/experiment_B/processed/test.parquet"

BASELINE_DIR = ROOT / "results/experiment_B/lof_baseline"
TUNING_DIR = ROOT / "results/experiment_B/lof_tuning"

INDEX_FILE = BASELINE_DIR / "lof_hnsw_index.bin"
KDIST_FILE = TUNING_DIR / "best_k_distance.npy"
LRD_FILE = TUNING_DIR / "best_training_lrd.npy"
TUNING_CONFIG_FILE = TUNING_DIR / "best_lof_configuration.json"

OUTPUT = ROOT / "results/experiment_B/lof_final_test"
OUTPUT.mkdir(parents=True, exist_ok=True)

K = 20
DIMENSIONS = 39
BATCH_SIZE = 20000
HNSW_EF_SEARCH = 100
HNSW_THREADS = 2
TARGET_VALIDATION_FPR = 0.01
EPSILON = 1e-12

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

METRICS_FILE = OUTPUT / "lof_final_metrics.json"
CONFIG_FILE = OUTPUT / "lof_configuration.json"
CONFUSION_FILE = OUTPUT / "confusion_matrix.csv"
CATEGORY_FILE = OUTPUT / "category_wise_metrics.csv"
TEST_SCORES_FILE = OUTPUT / "test_lof_scores.parquet"
TEST_SCORE_ARRAY_FILE = OUTPUT / "test_scores.npy"
TEST_LABEL_ARRAY_FILE = OUTPUT / "test_labels.npy"

# Protect existing results.
if any(path.exists() for path in [
    METRICS_FILE,
    CONFIG_FILE,
    CONFUSION_FILE,
    CATEGORY_FILE,
    TEST_SCORES_FILE,
    TEST_SCORE_ARRAY_FILE,
    TEST_LABEL_ARRAY_FILE,
]):
    raise FileExistsError(
        f"Output files already exist in {OUTPUT}. "
        "Do not overwrite previous results. Use a new output folder."
    )


def log(message):
    print(message, flush=True)


def get_row_count(path):
    return pq.ParquetFile(path).metadata.num_rows


def load_configuration():
    if not TUNING_CONFIG_FILE.exists():
        raise FileNotFoundError(TUNING_CONFIG_FILE)

    with open(TUNING_CONFIG_FILE, "r") as file:
        config = json.load(file)

    log("Selected LOF tuning configuration:")
    log(json.dumps(config, indent=4))

    # Check common configuration key names.
    selected_k = config.get(
        "best_k",
        config.get("K", config.get("k", K))
    )

    if int(selected_k) != K:
        raise ValueError(
            f"Expected selected K={K}, but configuration reports "
            f"K={selected_k}."
        )

    return config


def load_lof_components():
    log("Loading selected LOF-K20 configuration.")

    for path in [INDEX_FILE, KDIST_FILE, LRD_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required LOF file missing: {path}")

    log("Loading training k-distance values.")
    training_kdist = np.load(KDIST_FILE, mmap_mode="r")

    log("Loading training local reachability densities.")
    training_lrd = np.load(LRD_FILE, mmap_mode="r")

    if len(training_kdist) != len(training_lrd):
        raise ValueError("Training k-distance and LRD lengths differ.")

    log("Loading HNSW index.")

    index = hnswlib.Index(
        space="l2",
        dim=DIMENSIONS,
    )

    index.load_index(str(INDEX_FILE))
    index.set_ef(HNSW_EF_SEARCH)
    index.set_num_threads(HNSW_THREADS)

    index_count = index.get_current_count()

    if index_count != len(training_kdist):
        raise ValueError(
            f"HNSW index contains {index_count:,} records, "
            f"but training statistics contain {len(training_kdist):,}."
        )

    log(f"HNSW index records: {index_count:,}")
    log(f"Training statistics records: {len(training_lrd):,}")
    log(f"Selected K: {K}")
    log("LOF components loaded successfully.")

    return index, training_kdist, training_lrd


def calculate_lof_scores(X, index, training_kdist, training_lrd):
    """
    HNSW-based approximate novelty LOF scoring.

    HNSW L2 distances are squared Euclidean distances.
    Square root is applied before the LOF calculation.
    """

    neighbour_ids, squared_distances = index.knn_query(
        X,
        k=K,
        num_threads=HNSW_THREADS,
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0.0)
    )

    neighbour_kdistances = np.asarray(
        training_kdist[neighbour_ids],
        dtype=np.float64,
    )

    neighbour_lrd = np.asarray(
        training_lrd[neighbour_ids],
        dtype=np.float64,
    )

    reachability_distances = np.maximum(
        distances,
        neighbour_kdistances,
    )

    query_lrd = 1.0 / (
        np.mean(reachability_distances, axis=1) + EPSILON
    )

    lof_scores = (
        np.mean(neighbour_lrd, axis=1) / query_lrd
    )

    return lof_scores


def calibrate_threshold(index, training_kdist, training_lrd):
    log("")
    log("STARTING VALIDATION THRESHOLD CALIBRATION")

    total = get_row_count(VALIDATION_FILE)
    position = 0
    benign_scores = []

    parquet_file = pq.ParquetFile(VALIDATION_FILE)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label"],
    ):
        frame = batch.to_pandas()

        X = frame[FEATURES].to_numpy(dtype=np.float32)
        labels = frame["Label"].to_numpy(dtype=np.int8)

        scores = calculate_lof_scores(
            X,
            index,
            training_kdist,
            training_lrd,
        )

        benign_scores.extend(
            scores[labels == 0].tolist()
        )

        position += len(frame)

        log(
            f"Validation processed: "
            f"{position:,}/{total:,}"
        )

        del frame, X, labels, scores, batch
        gc.collect()

    benign_scores = np.asarray(
        benign_scores,
        dtype=np.float64,
    )

    if len(benign_scores) == 0:
        raise RuntimeError("No benign validation records found.")

    threshold = float(
        np.quantile(
            benign_scores,
            1.0 - TARGET_VALIDATION_FPR,
            method="linear",
        )
    )

    validation_fpr = float(
        np.mean(benign_scores >= threshold)
    )

    log("")
    log("VALIDATION CALIBRATION COMPLETED")
    log(f"Benign validation records: {len(benign_scores):,}")
    log(f"Selected threshold: {threshold:.12f}")
    log(f"Target validation FPR: {TARGET_VALIDATION_FPR:.6f}")
    log(f"Actual validation FPR: {validation_fpr:.8f}")

    del benign_scores
    gc.collect()

    return threshold, validation_fpr


def evaluate_test(index, training_kdist, training_lrd, threshold):
    log("")
    log("STARTING FINAL TEST EVALUATION")

    total = get_row_count(TEST_FILE)

    score_array = np.lib.format.open_memmap(
        TEST_SCORE_ARRAY_FILE,
        mode="w+",
        dtype=np.float64,
        shape=(total,),
    )

    label_array = np.lib.format.open_memmap(
        TEST_LABEL_ARRAY_FILE,
        mode="w+",
        dtype=np.int8,
        shape=(total,),
    )

    category_counts = {}

    tn = 0
    fp = 0
    fn = 0
    tp = 0

    position = 0
    writer = None

    parquet_file = pq.ParquetFile(TEST_FILE)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label", "Attack_Category"],
    ):
        frame = batch.to_pandas()

        X = frame[FEATURES].to_numpy(dtype=np.float32)
        labels = frame["Label"].to_numpy(dtype=np.int8)
        categories = frame["Attack_Category"].astype(str).to_numpy()

        scores = calculate_lof_scores(
            X,
            index,
            training_kdist,
            training_lrd,
        )

        predictions = (scores >= threshold).astype(np.int8)

        end = position + len(scores)

        score_array[position:end] = scores
        label_array[position:end] = labels

        tn += int(np.sum((labels == 0) & (predictions == 0)))
        fp += int(np.sum((labels == 0) & (predictions == 1)))
        fn += int(np.sum((labels == 1) & (predictions == 0)))
        tp += int(np.sum((labels == 1) & (predictions == 1)))

        for category in np.unique(categories):
            mask = (categories == category) & (labels == 1)

            if not np.any(mask):
                continue

            detected = int(np.sum(predictions[mask] == 1))
            count = int(np.sum(mask))

            if category not in category_counts:
                category_counts[category] = {
                    "records": 0,
                    "detected": 0,
                }

            category_counts[category]["records"] += count
            category_counts[category]["detected"] += detected

        result_frame = pd.DataFrame({
            "Label": labels,
            "Attack_Category": categories,
            "LOF_Score": scores,
            "Prediction": predictions,
        })

        table = pa.Table.from_pandas(
            result_frame,
            preserve_index=False,
        )

        if writer is None:
            writer = pq.ParquetWriter(
                TEST_SCORES_FILE,
                table.schema,
                compression="snappy",
            )

        writer.write_table(table)

        position = end

        log(
            f"Test processed: "
            f"{position:,}/{total:,}"
        )

        del frame, X, labels, categories
        del scores, predictions, result_frame, table, batch
        gc.collect()

    if writer is not None:
        writer.close()

    if position != total:
        raise RuntimeError(
            f"Test row count mismatch: processed {position:,}, "
            f"expected {total:,}."
        )

    score_array.flush()
    label_array.flush()

    log("")
    log("ALL TEST RECORDS PROCESSED.")
    log("Calculating final metrics.")

    labels = np.asarray(label_array)
    scores = np.asarray(score_array)
    predictions = (scores >= threshold).astype(np.int8)

    tn_check, fp_check, fn_check, tp_check = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    if (tn, fp, fn, tp) != (
        int(tn_check),
        int(fp_check),
        int(fn_check),
        int(tp_check),
    ):
        raise RuntimeError("Confusion matrix verification failed.")

    metrics = {
        "Experiment": "B",
        "Algorithm": "HNSW-based Approximate LOF",
        "K": K,
        "Test_Records": int(total),
        "Threshold": float(threshold),
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "F1_Score": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "FPR": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "ROC_AUC": float(roc_auc_score(labels, scores)),
        "PR_AUC": float(average_precision_score(labels, scores)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Sampling": False,
        "Approximate_Neighbour_Search": True,
    }

    pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual_Benign", "Actual_Attack"],
        columns=["Predicted_Benign", "Predicted_Attack"],
    ).to_csv(CONFUSION_FILE)

    category_rows = []

    for category, values in sorted(category_counts.items()):
        count = values["records"]
        detected = values["detected"]

        category_rows.append({
            "Attack_Category": category,
            "Records": count,
            "Detected": detected,
            "Missed": count - detected,
            "Recall": detected / count if count else 0.0,
        })

    pd.DataFrame(category_rows).to_csv(
        CATEGORY_FILE,
        index=False,
    )

    del labels, scores, predictions
    gc.collect()

    return metrics


def main():
    log("====================================================")
    log("EXPERIMENT B — LOF FINAL TEST")
    log("====================================================")
    log("Selected model: LOF-K20")
    log("All validation and test records will be processed.")
    log("No retraining. No sampling.")
    log("")

    tuning_config = load_configuration()

    index, training_kdist, training_lrd = load_lof_components()

    threshold, validation_fpr = calibrate_threshold(
        index,
        training_kdist,
        training_lrd,
    )

    metrics = evaluate_test(
        index,
        training_kdist,
        training_lrd,
        threshold,
    )

    metrics["Actual_Validation_FPR"] = validation_fpr

    config = {
        "Experiment": "B",
        "Algorithm": "HNSW-based Approximate LOF",
        "K": K,
        "Features": FEATURES,
        "Feature_Count": len(FEATURES),
        "HNSW_Index": str(INDEX_FILE),
        "Training_K_Distance_File": str(KDIST_FILE),
        "Training_LRD_File": str(LRD_FILE),
        "HNSW_Space": "l2",
        "HNSW_Distance_Conversion": (
            "Square root applied to HNSW squared L2 distances"
        ),
        "HNSW_EF_Search": HNSW_EF_SEARCH,
        "HNSW_Threads": HNSW_THREADS,
        "Batch_Size": BATCH_SIZE,
        "Epsilon": EPSILON,
        "Threshold_Calibration": (
            "99th percentile of benign validation anomaly scores"
        ),
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Actual_Validation_FPR": validation_fpr,
        "All_Validation_Records_Processed": True,
        "All_Test_Records_Processed": True,
        "Sampling": False,
        "Retraining": False,
        "Approximate_Neighbour_Search": True,
        "Original_Tuning_Configuration": tuning_config,
    }

    with open(METRICS_FILE, "w") as file:
        json.dump(metrics, file, indent=4)

    with open(CONFIG_FILE, "w") as file:
        json.dump(config, file, indent=4)

    log("")
    log("====================================================")
    log("EXPERIMENT B LOF FINAL TEST COMPLETED")
    log("====================================================")
    log(json.dumps(metrics, indent=4))
    log("")
    log(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

