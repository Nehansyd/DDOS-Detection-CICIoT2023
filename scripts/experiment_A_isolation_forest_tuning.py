
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.ensemble import IsolationForest


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/train.parquet"
)

VALIDATION_PATH = (
    PROJECT_DIR / "dataset/processed/stage3/validation.parquet"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_A/isolation_forest_tuning"
)

BATCH_SIZE = 20000
RANDOM_STATE = 42
TARGET_VALIDATION_FPR = 0.01
N_JOBS = 2

# Every tree receives all training records.
MAX_SAMPLES = 1.0

# All 39 features are retained.
MAX_FEATURES = 1.0

# Hyperparameter configurations.
N_ESTIMATORS_OPTIONS = [100, 200, 300]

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


# ============================================================
# 2. VERIFY INPUTS
# ============================================================

def check_inputs():

    for path in [TRAIN_PATH, VALIDATION_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {path}"
            )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Existing results will not be overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True)

    for path in [TRAIN_PATH, VALIDATION_PATH]:

        parquet = pq.ParquetFile(path)

        missing = set(FEATURES + ["Label"]) - set(
            parquet.schema.names
        )

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )

    print("Input files verified.")


# ============================================================
# 3. LOAD COMPLETE TRAINING DATA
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
            "Experiment A training data must contain "
            "only benign records."
        )

    X_train = table.select(FEATURES).to_pandas().to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X_train).all():
        raise ValueError(
            "Non-finite training values detected."
        )

    print(f"Training records: {len(X_train):,}")
    print(f"Features: {X_train.shape[1]}")

    return X_train


# ============================================================
# 4. SCORE COMPLETE VALIDATION DATA
# ============================================================

def score_validation(model, candidate_name):

    print(
        f"\nScoring complete validation dataset: {candidate_name}"
    )

    parquet = pq.ParquetFile(VALIDATION_PATH)

    total_records = parquet.metadata.num_rows

    score_path = (
        OUTPUT_DIR / f"{candidate_name}_validation_scores.dat"
    )

    label_path = (
        OUTPUT_DIR / f"{candidate_name}_validation_labels.dat"
    )

    scores_map = np.memmap(
        score_path,
        dtype=np.float32,
        mode="w+",
        shape=(total_records,)
    )

    labels_map = np.memmap(
        label_path,
        dtype=np.int8,
        mode="w+",
        shape=(total_records,)
    )

    position = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label"]
    ):

        df = batch.to_pandas()

        X = df[FEATURES].to_numpy(dtype=np.float32)

        labels = df["Label"].to_numpy(dtype=np.int8)

        anomaly_scores = -model.decision_function(X)

        end = position + len(df)

        scores_map[position:end] = anomaly_scores
        labels_map[position:end] = labels

        position = end

        if position % 1000000 < BATCH_SIZE:
            print(
                f"Validation processed: {position:,}/"
                f"{total_records:,}"
            )

    scores_map.flush()
    labels_map.flush()

    if position != total_records:
        raise ValueError(
            "Validation record count mismatch."
        )

    return (
        scores_map,
        labels_map,
        score_path,
        label_path,
        total_records
    )


# ============================================================
# 5. CALIBRATE THRESHOLD ON BENIGN VALIDATION DATA
# ============================================================

def calibrate_threshold(scores_map, labels_map):

    print("\nCalibrating threshold...")

    benign_mask = np.asarray(labels_map) == 0

    benign_scores = np.asarray(scores_map)[benign_mask]

    if len(benign_scores) == 0:
        raise ValueError(
            "No benign validation records found."
        )

    threshold = float(
        np.quantile(
            benign_scores,
            1.0 - TARGET_VALIDATION_FPR
        )
    )

    observed_fpr = float(
        np.mean(benign_scores >= threshold)
    )

    print(f"Threshold: {threshold:.12f}")
    print(f"Observed validation FPR: {observed_fpr:.6f}")

    return threshold, observed_fpr


# ============================================================
# 6. CALCULATE VALIDATION METRICS
# ============================================================

def calculate_validation_metrics(
    scores_map,
    labels_map,
    threshold,
    total_records
):

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for start in range(0, total_records, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_records)

        scores = np.asarray(scores_map[start:end])
        labels = np.asarray(labels_map[start:end])

        predicted = scores >= threshold

        benign = labels == 0
        attack = labels == 1

        tp += int(np.sum(predicted & attack))
        fp += int(np.sum(predicted & benign))
        tn += int(np.sum(~predicted & benign))
        fn += int(np.sum(~predicted & attack))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (tp + tn) / total_records

    fpr = fp / (fp + tn) if fp + tn else 0

    if tp + fp + tn + fn != total_records:
        raise ValueError(
            "Validation confusion matrix total mismatch."
        )

    return {
        "Validation_Records": total_records,
        "True_Positive": tp,
        "False_Positive": fp,
        "True_Negative": tn,
        "False_Negative": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Validation_FPR": fpr,
        "Threshold": threshold
    }


# ============================================================
# 7. REMOVE TEMPORARY MEMORY MAPS
# ============================================================

def remove_temporary_files(
    scores_map,
    labels_map,
    score_path,
    label_path
):

    scores_map.flush()
    labels_map.flush()

    del scores_map
    del labels_map

    gc.collect()

    score_path.unlink(missing_ok=True)
    label_path.unlink(missing_ok=True)


# ============================================================
# 8. RUN ONE HYPERPARAMETER CONFIGURATION
# ============================================================

def run_candidate(X_train, n_estimators):

    candidate_name = f"IF_trees_{n_estimators}"

    print("\n" + "=" * 65)
    print(f"RUNNING CONFIGURATION: {candidate_name}")
    print("=" * 65)

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=MAX_SAMPLES,
        contamination="auto",
        max_features=MAX_FEATURES,
        bootstrap=False,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

    training_start = time.time()

    print("\nTraining Isolation Forest...")
    print(f"Training records supplied: {len(X_train):,}")
    print(f"Records per tree: {len(X_train):,}")
    print(f"Number of trees: {n_estimators}")

    model.fit(X_train)

    training_time = time.time() - training_start

    print(
        f"Training completed in {training_time:.2f} seconds."
    )

    (
        scores_map,
        labels_map,
        score_path,
        label_path,
        validation_total
    ) = score_validation(model, candidate_name)

    threshold, observed_fpr = calibrate_threshold(
        scores_map,
        labels_map
    )

    metrics = calculate_validation_metrics(
        scores_map,
        labels_map,
        threshold,
        validation_total
    )

    metrics["Configuration"] = candidate_name
    metrics["N_Estimators"] = n_estimators
    metrics["Max_Samples"] = "1.0 (all training records)"
    metrics["Max_Features"] = "1.0 (all 39 features)"
    metrics["Training_Time_Seconds"] = training_time
    metrics["Observed_Validation_Benign_FPR"] = observed_fpr

    remove_temporary_files(
        scores_map,
        labels_map,
        score_path,
        label_path
    )

    del model
    gc.collect()

    print("\nValidation results:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    return metrics


# ============================================================
# 9. MAIN
# ============================================================

def main():

    experiment_start = time.time()

    print("=" * 65)
    print("EXPERIMENT A - ISOLATION FOREST HYPERPARAMETER TUNING")
    print("=" * 65)

    check_inputs()

    X_train = load_training_data()

    candidate_results = []

    for n_estimators in N_ESTIMATORS_OPTIONS:

        metrics = run_candidate(
            X_train,
            n_estimators
        )

        candidate_results.append(metrics)

        pd.DataFrame(candidate_results).to_csv(
            OUTPUT_DIR / "tuning_results.csv",
            index=False
        )

    results_df = pd.DataFrame(candidate_results)

    # Primary selection criterion:
    # Highest validation recall at the calibrated benign FPR.
    # F1 is used as a tie-breaker.

    results_df = results_df.sort_values(
        by=["Recall", "F1_Score"],
        ascending=[False, False]
    )

    best_result = results_df.iloc[0].to_dict()

    best_estimators = int(
        best_result["N_Estimators"]
    )

    print("\n" + "=" * 65)
    print("BEST CONFIGURATION SELECTED")
    print("=" * 65)

    print(f"Best number of trees: {best_estimators}")
    print(f"Validation recall: {best_result['Recall']:.6f}")
    print(f"Validation F1: {best_result['F1_Score']:.6f}")
    print(
        f"Validation FPR: "
        f"{best_result['Validation_FPR']:.6f}"
    )

    print("\nRetraining and saving the best model...")

    best_model = IsolationForest(
        n_estimators=best_estimators,
        max_samples=MAX_SAMPLES,
        contamination="auto",
        max_features=MAX_FEATURES,
        bootstrap=False,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

    best_model.fit(X_train)

    joblib.dump(
        best_model,
        OUTPUT_DIR / "best_isolation_forest_model.joblib"
    )

    best_configuration = {
        "Experiment": "Experiment A",
        "Model": "Isolation Forest",
        "Training_Records": len(X_train),
        "Validation_Records": int(
            best_result["Validation_Records"]
        ),
        "Number_of_Features": len(FEATURES),
        "N_Estimators": best_estimators,
        "Max_Samples": 1.0,
        "Max_Features": 1.0,
        "Contamination": "auto",
        "Bootstrap": False,
        "Random_State": RANDOM_STATE,
        "N_Jobs": N_JOBS,
        "Target_Validation_Benign_FPR": TARGET_VALIDATION_FPR,
        "Selected_By": (
            "Highest validation recall; F1 used as tie-breaker"
        ),
        "Best_Validation_Recall": float(
            best_result["Recall"]
        ),
        "Best_Validation_F1": float(
            best_result["F1_Score"]
        ),
        "Best_Validation_FPR": float(
            best_result["Validation_FPR"]
        ),
        "Test_Data_Used_During_Tuning": False,
        "All_Training_Records_Used_Per_Tree": True
    }

    with open(
        OUTPUT_DIR / "best_configuration.json",
        "w"
    ) as file:

        json.dump(best_configuration, file, indent=4)

    elapsed = time.time() - experiment_start

    print("\n" + "=" * 65)
    print("EXPERIMENT A ISOLATION FOREST TUNING COMPLETED")
    print("=" * 65)

    print(
        results_df[
            [
                "Configuration",
                "N_Estimators",
                "Recall",
                "F1_Score",
                "Validation_FPR",
                "Training_Time_Seconds"
            ]
        ].to_string(index=False)
    )

    print(f"\nTotal elapsed time: {elapsed:.2f} seconds")

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

