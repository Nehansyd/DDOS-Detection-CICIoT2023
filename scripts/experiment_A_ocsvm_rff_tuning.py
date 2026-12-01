
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDOneClassSVM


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

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_A/ocsvm_rff_dimension_tuning"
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

COMPONENT_CONFIGURATIONS = [256, 512, 1024]

# Standardized features: fixed RBF gamma.
GAMMA = 1.0 / len(FEATURES)

# Held constant in this first tuning stage.
NU = 0.05

RANDOM_STATE = 42
BATCH_SIZE = 10_000

TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK FILES AND OUTPUT DIRECTORY
# ============================================================

print("=" * 75)
print("EXPERIMENT A - APPROXIMATE ONE-CLASS SVM")
print("RANDOM FOURIER FEATURE DIMENSION TUNING")
print("=" * 75)

for path in [TRAIN_PATH, VALIDATION_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput folder already exists:\n{OUTPUT_DIR}\n"
        "This script will not overwrite previous results."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

train_file = pq.ParquetFile(TRAIN_PATH)
validation_file = pq.ParquetFile(VALIDATION_PATH)

n_train = train_file.metadata.num_rows
n_validation = validation_file.metadata.num_rows

print("\nTraining records:", f"{n_train:,}")
print("Validation records:", f"{n_validation:,}")
print("Features:", len(FEATURES))
print("Test data: NOT USED")


# ============================================================
# 3. FUNCTION: TRAIN ONE CONFIGURATION
# ============================================================

def train_configuration(n_components):

    print("\nTraining configuration:", n_components, "components")

    transformer = RBFSampler(
        gamma=GAMMA,
        n_components=n_components,
        random_state=RANDOM_STATE
    )

    model = SGDOneClassSVM(
        nu=NU,
        random_state=RANDOM_STATE,
        shuffle=False,
        learning_rate="optimal",
        fit_intercept=True,
        average=False
    )

    position = 0
    first_batch = True

    training_start = time.time()

    for batch_number, batch in enumerate(
        train_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=FEATURES + ["Label"]
        ),
        start=1
    ):

        batch_df = batch.to_pandas()

        labels = batch_df["Label"].to_numpy(dtype=np.int8)

        if not np.all(labels == 0):
            raise ValueError(
                "Training data contains attack records. "
                "Only benign training records are allowed."
            )

        X_batch = batch_df[FEATURES].to_numpy(dtype=np.float32)

        if not np.isfinite(X_batch).all():
            raise ValueError("Non-finite training values detected.")

        # Fit the random feature mapping once.
        if first_batch:
            transformer.fit(X_batch)
            first_batch = False

        X_transformed = transformer.transform(X_batch)

        # Incremental training on every batch.
        model.partial_fit(X_transformed)

        position += len(batch_df)

        if batch_number % 20 == 0:
            print(
                f"  Training progress: {position:,}/{n_train:,}"
            )

        del (
            batch_df,
            labels,
            X_batch,
            X_transformed
        )

        if batch_number % 20 == 0:
            gc.collect()

    if position != n_train:
        raise RuntimeError(
            f"Training count mismatch: {position} vs {n_train}"
        )

    training_time = time.time() - training_start

    print("All training records processed:", position)
    print("Training time:", round(training_time, 2), "seconds")

    return transformer, model, training_time


# ============================================================
# 4. FUNCTION: SCORE ALL VALIDATION RECORDS
# ============================================================

def score_validation(transformer, model, n_components):

    score_path = (
        OUTPUT_DIR / f"temporary_scores_{n_components}.dat"
    )

    label_path = (
        OUTPUT_DIR / f"temporary_labels_{n_components}.dat"
    )

    scores = np.memmap(
        score_path,
        dtype=np.float32,
        mode="w+",
        shape=(n_validation,)
    )

    labels_map = np.memmap(
        label_path,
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

        X_transformed = transformer.transform(X_batch)

        # Higher anomaly score means more anomalous.
        batch_scores = -model.decision_function(X_transformed)

        end_position = position + len(batch_df)

        scores[position:end_position] = batch_scores
        labels_map[position:end_position] = y_batch

        position = end_position

        if batch_number % 200 == 0:
            print(
                f"  Validation progress: "
                f"{position:,}/{n_validation:,}"
            )

        del (
            batch_df,
            X_batch,
            y_batch,
            X_transformed,
            batch_scores
        )

        if batch_number % 200 == 0:
            gc.collect()

    if position != n_validation:
        raise RuntimeError(
            f"Validation count mismatch: {position} vs {n_validation}"
        )

    scores.flush()
    labels_map.flush()

    validation_time = time.time() - validation_start

    return (
        scores,
        labels_map,
        score_path,
        label_path,
        validation_time
    )


# ============================================================
# 5. FUNCTION: CALCULATE METRICS
# ============================================================

def evaluate_validation(scores, labels_map):

    # Obtain the benign validation scores for threshold calibration.
    benign_mask = np.asarray(labels_map) == 0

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

        batch_scores = np.asarray(scores[start_row:end_row])
        batch_labels = np.asarray(labels_map[start_row:end_row])

        predictions = (
            batch_scores >= threshold
        ).astype(np.int8)

        tp += int(np.sum((predictions == 1) & (batch_labels == 1)))
        fp += int(np.sum((predictions == 1) & (batch_labels == 0)))
        tn += int(np.sum((predictions == 0) & (batch_labels == 0)))
        fn += int(np.sum((predictions == 0) & (batch_labels == 1)))

        del batch_scores, batch_labels, predictions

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
# 6. RUN FEATURE DIMENSION CONFIGURATIONS
# ============================================================

print("\n" + "=" * 75)
print("STEP 1: RUNNING FEATURE DIMENSION CONFIGURATIONS")
print("=" * 75)

all_results = []

best_result = None
best_transformer = None
best_model = None

overall_start = time.time()

for n_components in COMPONENT_CONFIGURATIONS:

    print("\n" + "-" * 75)
    print(f"RFF COMPONENTS: {n_components}")
    print("-" * 75)

    transformer, model, training_time = train_configuration(
        n_components
    )

    (
        scores,
        labels_map,
        score_path,
        label_path,
        validation_time
    ) = score_validation(
        transformer,
        model,
        n_components
    )

    metrics = evaluate_validation(scores, labels_map)

    result = {
        "Configuration": f"RFF-{n_components}",
        "RFF_Components": n_components,
        "Gamma": GAMMA,
        "Nu": NU,
        "Training_Records": n_train,
        "Validation_Records": n_validation,
        "Number_of_Features": len(FEATURES),
        "Training_Time_Seconds": training_time,
        "Validation_Time_Seconds": validation_time,
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Random_State": RANDOM_STATE,
        **metrics
    }

    all_results.append(result)

    print("\nVALIDATION RESULTS")
    print("Components:", n_components)
    print("Threshold:", metrics["Threshold"])
    print("Accuracy:", round(metrics["Validation_Accuracy"], 6))
    print("Precision:", round(metrics["Validation_Precision"], 6))
    print("Recall:", round(metrics["Validation_Recall"], 6))
    print("F1:", round(metrics["Validation_F1"], 6))
    print("FPR:", round(metrics["Validation_FPR"], 6))

    # Select highest validation recall; F1 breaks ties.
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

        best_transformer = transformer
        best_model = model

        print("\nCurrent best configuration:", n_components)

    # Release validation memory maps.
    del scores, labels_map
    gc.collect()

    score_path.unlink(missing_ok=True)
    label_path.unlink(missing_ok=True)

    if model is not best_model:
        del transformer, model

    gc.collect()


# ============================================================
# 7. SAVE RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 2: SAVING RESULTS")
print("=" * 75)

results_df = pd.DataFrame(all_results)

results_csv = OUTPUT_DIR / "rff_dimension_tuning_results.csv"

results_df.to_csv(results_csv, index=False)

best_model_path = OUTPUT_DIR / "best_approximate_ocsvm_model.joblib"

joblib.dump(
    {
        "transformer": best_transformer,
        "model": best_model
    },
    best_model_path,
    compress=3
)

best_configuration = {
    "Experiment": "A",
    "Algorithm": "RFF-based Approximate One-Class SVM",
    "Implementation": (
        "RBFSampler with SGDOneClassSVM incremental training"
    ),
    "Selection_Basis": (
        "Highest validation recall; validation F1 used as tie-breaker"
    ),
    "Test_Data_Used_During_Tuning": False,
    "Training_Records": n_train,
    "Validation_Records": n_validation,
    "Features": FEATURES,
    "Selected_RFF_Components": best_result["RFF_Components"],
    "Gamma": GAMMA,
    "Nu": NU,
    "Best_Configuration": best_result
}

config_path = OUTPUT_DIR / "best_configuration.json"

with open(config_path, "w") as file:
    json.dump(best_configuration, file, indent=4)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT A APPROXIMATE OCSVM DIMENSION TUNING COMPLETED")
print("=" * 75)

print("\nTUNING COMPARISON")

print(
    results_df[
        [
            "Configuration",
            "Validation_Recall",
            "Validation_F1",
            "Validation_FPR",
            "Training_Time_Seconds",
            "Validation_Time_Seconds"
        ]
    ].to_string(index=False)
)

print("\nBEST CONFIGURATION")
print("RFF components:", best_result["RFF_Components"])
print("Nu:", NU)
print("Gamma:", GAMMA)
print("Validation recall:", best_result["Validation_Recall"])
print("Validation F1:", best_result["Validation_F1"])
print("Validation FPR:", best_result["Validation_FPR"])
print("Threshold:", best_result["Threshold"])

print("\nSAVED FILES")
print(results_csv)
print(best_model_path)
print(config_path)

print(
    "\nTotal elapsed time:",
    round(time.time() - overall_start, 2),
    "seconds"
)

print("\nIMPORTANT:")
print("- All benign training records were processed.")
print("- All validation records were processed for every configuration.")
print("- No sampling was performed.")
print("- Test data was not accessed.")
print("- RBF mapping is approximate using Random Fourier Features.")
print("- SGDOneClassSVM was trained incrementally.")
print("- Previous experiment results were not overwritten.")

del best_transformer, best_model
gc.collect()

print("\nNEXT: Review the three RFF dimension configurations.")

