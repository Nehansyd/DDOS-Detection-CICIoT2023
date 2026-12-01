
import json
import time
from pathlib import Path
from collections import defaultdict

import hnswlib
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_DIR / "dataset/experiment_B/processed/train.parquet"
VALIDATION_PATH = PROJECT_DIR / "dataset/experiment_B/processed/validation.parquet"
TEST_PATH = PROJECT_DIR / "dataset/experiment_B/processed/test.parquet"

OUTPUT_DIR = PROJECT_DIR / "results/experiment_B/lof_baseline"

BATCH_SIZE = 10000
K = 20
M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 100
NUM_THREADS = 2
RANDOM_SEED = 42
TARGET_FPR = 0.01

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

METADATA = ["Label", "Attack_Category", "Source_File"]


# ============================================================
# 2. CHECK INPUTS
# ============================================================

def check_inputs():

    for path in [TRAIN_PATH, VALIDATION_PATH, TEST_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}. "
            "No existing results will be overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True)

    for path in [TRAIN_PATH, VALIDATION_PATH, TEST_PATH]:

        parquet = pq.ParquetFile(path)

        missing = set(FEATURES + METADATA) - set(
            parquet.schema.names
        )

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )


# ============================================================
# 3. LOAD ALL BENIGN TRAINING RECORDS
# ============================================================

def load_training_data():

    print("\nLoading all benign training records...")

    table = pq.read_table(
        TRAIN_PATH,
        columns=FEATURES + ["Label"]
    )

    labels = table["Label"].to_numpy()

    if not np.all(labels == 0):
        raise ValueError(
            "Training data contains non-benign records."
        )

    X = table.select(FEATURES).to_pandas().to_numpy(
        dtype=np.float32
    )

    if len(X) <= K:
        raise ValueError("Insufficient training records.")

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite training feature values detected."
        )

    print(f"Training records loaded: {len(X):,}")
    print(f"Features: {X.shape[1]}")

    return X


# ============================================================
# 4. BUILD HNSW INDEX
# ============================================================

def build_index(X):

    print("\nBuilding HNSW index using ALL training records...")

    index = hnswlib.Index(
        space="l2",
        dim=len(FEATURES)
    )

    index.init_index(
        max_elements=len(X),
        ef_construction=EF_CONSTRUCTION,
        M=M,
        random_seed=RANDOM_SEED
    )

    index.set_num_threads(NUM_THREADS)

    ids = np.arange(len(X), dtype=np.int32)

    index.add_items(
        X,
        ids,
        num_threads=NUM_THREADS
    )

    index.set_ef(EF_SEARCH)

    print("HNSW index construction completed.")
    print(f"Indexed records: {index.get_current_count():,}")

    return index


# ============================================================
# 5. BUILD TRAINING NEIGHBOUR DENSITY INFORMATION
# ============================================================

def calculate_training_density(index, X):

    print("\nCalculating training neighbourhoods...")

    n = len(X)

    neighbour_ids = np.empty(
        (n, K),
        dtype=np.int32
    )

    neighbour_distances = np.empty(
        (n, K),
        dtype=np.float32
    )

    k_distance = np.empty(
        n,
        dtype=np.float32
    )

    for start in range(0, n, BATCH_SIZE):

        end = min(start + BATCH_SIZE, n)

        labels, distances = index.knn_query(
            X[start:end],
            k=K + 1,
            num_threads=NUM_THREADS
        )

        for local_row in range(end - start):

            own_id = start + local_row

            row_ids = labels[local_row]
            row_distances = distances[local_row]

            keep = row_ids != own_id

            selected_ids = row_ids[keep][:K]
            selected_distances = row_distances[keep][:K]

            if len(selected_ids) < K:
                raise RuntimeError(
                    f"Could not find {K} neighbours "
                    f"for training record {own_id}"
                )

            # HNSW L2 distances are squared Euclidean distances.
            selected_distances = np.sqrt(
                np.maximum(selected_distances, 0)
            )

            neighbour_ids[own_id] = selected_ids
            neighbour_distances[own_id] = selected_distances

            k_distance[own_id] = np.max(
                selected_distances
            )

        if end % 50000 < BATCH_SIZE:
            print(
                f"Training density preparation: "
                f"{end:,}/{n:,}"
            )

    # Local reachability density:
    # lrd(p) = 1 / mean(max(distance(p,o), k_distance(o)))

    neighbour_kdistances = k_distance[neighbour_ids]

    reachability = np.maximum(
        neighbour_distances,
        neighbour_kdistances
    )

    mean_reachability = np.mean(
        reachability,
        axis=1
    )

    lrd = 1.0 / np.maximum(
        mean_reachability,
        1e-12
    )

    if not np.isfinite(lrd).all():
        raise ValueError(
            "Invalid training density values."
        )

    print("\nTraining density calculation completed.")

    return neighbour_ids, k_distance, lrd


# ============================================================
# 6. SCORE NEW RECORDS USING LOF
# ============================================================

def score_records(index, lrd, k_distance, X):

    labels, squared_distances = index.knn_query(
        X,
        k=K,
        num_threads=NUM_THREADS
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0)
    )

    neighbour_lrd = lrd[labels]
    neighbour_kdist = k_distance[labels]

    reachability = np.maximum(
        distances,
        neighbour_kdist
    )

    mean_reachability = np.mean(
        reachability,
        axis=1
    )

    query_lrd = 1.0 / np.maximum(
        mean_reachability,
        1e-12
    )

    # Higher LOF means more anomalous.
    lof_scores = np.mean(
        neighbour_lrd,
        axis=1
    ) / query_lrd

    return lof_scores.astype(np.float32)


# ============================================================
# 7. VALIDATION SCORING
# ============================================================

def score_validation(index, lrd, k_distance):

    print("\nScoring ALL validation records...")

    parquet = pq.ParquetFile(VALIDATION_PATH)

    benign_scores = []

    total = 0
    benign_total = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label"]
    ):

        df = batch.to_pandas()

        X = df[FEATURES].to_numpy(dtype=np.float32)
        labels = df["Label"].to_numpy()

        scores = score_records(
            index, lrd, k_distance, X
        )

        benign_mask = labels == 0

        benign_scores.append(scores[benign_mask])

        total += len(df)
        benign_total += int(benign_mask.sum())

        if total % 1000000 < BATCH_SIZE:
            print(
                f"Validation processed: {total:,}"
            )

    benign_scores = np.concatenate(benign_scores)

    if len(benign_scores) == 0:
        raise ValueError(
            "No benign validation records."
        )

    threshold = float(
        np.quantile(
            benign_scores,
            1.0 - TARGET_FPR
        )
    )

    observed_fpr = float(
        np.mean(benign_scores >= threshold)
    )

    print("\nValidation completed.")
    print(f"Validation records: {total:,}")
    print(f"Benign validation records: {benign_total:,}")
    print(f"Threshold: {threshold:.10f}")
    print(f"Observed validation FPR: {observed_fpr:.6f}")

    return threshold, total, benign_total, observed_fpr


# ============================================================
# 8. STREAM TEST SCORING AND METRICS
# ============================================================

def evaluate_test(index, lrd, k_distance, threshold):

    print("\nScoring ALL test records...")

    parquet = pq.ParquetFile(TEST_PATH)

    writer = None

    confusion = {
        "TP": 0,
        "FP": 0,
        "TN": 0,
        "FN": 0
    }

    category_counts = defaultdict(
        lambda: {
            "records": 0,
            "detected": 0
        }
    )

    total = 0

    try:

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=FEATURES + METADATA
        ):

            df = batch.to_pandas()

            X = df[FEATURES].to_numpy(dtype=np.float32)

            labels = df["Label"].to_numpy()

            categories = (
                df["Attack_Category"].astype(str).to_numpy()
            )

            scores = score_records(
                index, lrd, k_distance, X
            )

            predicted = scores >= threshold

            benign = labels == 0
            attack = labels == 1

            confusion["TP"] += int(
                np.sum(predicted & attack)
            )

            confusion["FP"] += int(
                np.sum(predicted & benign)
            )

            confusion["TN"] += int(
                np.sum(~predicted & benign)
            )

            confusion["FN"] += int(
                np.sum(~predicted & attack)
            )

            for category in np.unique(categories[attack]):

                mask = attack & (categories == category)

                category_counts[category]["records"] += int(
                    mask.sum()
                )

                category_counts[category]["detected"] += int(
                    np.sum(predicted[mask])
                )

            output = pd.DataFrame({
                "Attack_Category": categories,
                "Label": labels,
                "Source_File": df["Source_File"].astype(str),
                "LOF_Score": scores,
                "Predicted_Label": predicted.astype(np.int8)
            })

            table = pa.Table.from_pandas(
                output,
                preserve_index=False
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    OUTPUT_DIR / "test_lof_scores.parquet",
                    table.schema,
                    compression="snappy"
                )

            writer.write_table(table)

            total += len(df)

            if total % 1000000 < BATCH_SIZE:
                print(
                    f"Test processed: {total:,}"
                )

    finally:

        if writer is not None:
            writer.close()

    if total == 0:
        raise ValueError("No test records were processed.")

    if sum(confusion.values()) != total:
        raise ValueError("Confusion matrix total mismatch.")

    tp = confusion["TP"]
    fp = confusion["FP"]
    tn = confusion["TN"]
    fn = confusion["FN"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (tp + tn) / total
    fpr = fp / (fp + tn) if fp + tn else 0

    summary = {
        "Test_Records": total,
        "True_Positive": tp,
        "False_Positive": fp,
        "True_Negative": tn,
        "False_Negative": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "False_Positive_Rate": fpr
    }

    category_rows = []

    for category, counts in category_counts.items():

        records = counts["records"]
        detected = counts["detected"]

        category_rows.append({
            "Attack_Category": category,
            "Attack_Records": records,
            "Detected_Attacks": detected,
            "Missed_Attacks": records - detected,
            "Recall": detected / records if records else 0
        })

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "lof_metrics.csv",
        index=False
    )

    pd.DataFrame([confusion]).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv",
        index=False
    )

    pd.DataFrame(category_rows).to_csv(
        OUTPUT_DIR / "category_wise_metrics.csv",
        index=False
    )

    return summary


# ============================================================
# 9. SAVE EXPERIMENT CONFIGURATION
# ============================================================

def save_configuration(
    training_records,
    validation_records,
    validation_benign,
    validation_fpr,
    test_metrics
):

    config = {
        "Experiment": "Experiment B",
        "Model": "HNSW-based Approximate LOF",
        "Training_Records": training_records,
        "Validation_Records": validation_records,
        "Validation_Benign_Records": validation_benign,
        "Test_Records": test_metrics["Test_Records"],
        "Number_of_Features": len(FEATURES),
        "K_Neighbours": K,
        "HNSW_M": M,
        "EF_Construction": EF_CONSTRUCTION,
        "EF_Search": EF_SEARCH,
        "Threads": NUM_THREADS,
        "Random_State": RANDOM_SEED,
        "Target_Validation_FPR": TARGET_FPR,
        "Observed_Validation_FPR": validation_fpr,
        "Threshold_Calibration": (
            "99th percentile of benign validation LOF scores"
        ),
        "Neighbour_Search": "Approximate HNSW",
        "Training_Sampling": False,
        "Validation_Sampling": False,
        "Test_Sampling": False
    }

    with open(
        OUTPUT_DIR / "lof_configuration.json",
        "w"
    ) as file:

        json.dump(config, file, indent=4)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    start = time.time()

    print("=" * 65)
    print("EXPERIMENT B - FULL-DATA HNSW LOF")
    print("=" * 65)

    check_inputs()

    X = load_training_data()

    index = build_index(X)

    # Save the full training neighbour index.
    index.save_index(
        str(OUTPUT_DIR / "lof_hnsw_index.bin")
    )

    neighbour_ids, k_distance, lrd = (
        calculate_training_density(index, X)
    )

    # Neighbour IDs are retained for reproducibility/audit.
    np.save(
        OUTPUT_DIR / "training_neighbour_ids.npy",
        neighbour_ids
    )

    np.save(
        OUTPUT_DIR / "training_k_distance.npy",
        k_distance
    )

    np.save(
        OUTPUT_DIR / "training_local_reachability_density.npy",
        lrd
    )

    threshold, validation_total, validation_benign, validation_fpr = (
        score_validation(index, lrd, k_distance)
    )

    metrics = evaluate_test(
        index,
        lrd,
        k_distance,
        threshold
    )

    save_configuration(
        len(X),
        validation_total,
        validation_benign,
        validation_fpr,
        metrics
    )

    elapsed = time.time() - start

    print("\n" + "=" * 65)
    print("FULL-DATA LOF EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"Training records: {len(X):,}")
    print(f"Validation records: {validation_total:,}")
    print(f"Test records: {metrics['Test_Records']:,}")

    print("\nTEST METRICS")

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value:,}")

    print(f"\nElapsed time: {elapsed:.2f} seconds")
    print(f"Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

