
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

TRAIN_PATH = PROJECT_DIR / "dataset/processed/stage3/train.parquet"
VALIDATION_PATH = PROJECT_DIR / "dataset/processed/stage3/validation.parquet"

OUTPUT_DIR = PROJECT_DIR / "results/experiment_A/ocsvm_nu_tuning"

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

RFF_COMPONENTS = 1024
GAMMA = 1.0 / len(FEATURES)

NU_CONFIGURATIONS = [0.01, 0.05, 0.10]

RANDOM_STATE = 42
BATCH_SIZE = 10_000
TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK FILES
# ============================================================

print("=" * 75)
print("EXPERIMENT A - APPROXIMATE OCSVM NU TUNING")
print("=" * 75)

for path in [TRAIN_PATH, VALIDATION_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists:\n{OUTPUT_DIR}\n"
        "Existing results will not be overwritten."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

train_file = pq.ParquetFile(TRAIN_PATH)
validation_file = pq.ParquetFile(VALIDATION_PATH)

n_train = train_file.metadata.num_rows
n_validation = validation_file.metadata.num_rows

print("Training records:", f"{n_train:,}")
print("Validation records:", f"{n_validation:,}")
print("Features:", len(FEATURES))
print("RFF components:", RFF_COMPONENTS)
print("Gamma:", GAMMA)
print("Test data: NOT USED")


# ============================================================
# 3. CREATE FIXED RANDOM FOURIER FEATURE TRANSFORMER
# ============================================================

print("\n" + "=" * 75)
print("STEP 1: INITIALIZING RFF TRANSFORMER")
print("=" * 75)

transformer = RBFSampler(
    gamma=GAMMA,
    n_components=RFF_COMPONENTS,
    random_state=RANDOM_STATE
)

# RBFSampler generates its random mapping independently
# of the data values. Fit once and reuse the same mapping.
first_batch = next(
    train_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES
    )
)

first_df = first_batch.to_pandas()
first_X = first_df[FEATURES].to_numpy(dtype=np.float32)

transformer.fit(first_X)

del first_batch, first_df, first_X
gc.collect()

print("RFF transformer initialized.")
print("All configurations will use the same random mapping.")


# ============================================================
# 4. FUNCTION: TRAIN MODEL FOR ONE NU
# ============================================================

def train_model(nu):

    model = SGDOneClassSVM(
        nu=nu,
        random_state=RANDOM_STATE,
        shuffle=False,
        learning_rate="optimal",
        fit_intercept=True,
        average=False
    )

    position = 0
    start_time = time.time()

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
                "Training data contains attack records."
            )

        X_batch = batch_df[FEATURES].to_numpy(dtype=np.float32)

        if not np.isfinite(X_batch).all():
            raise ValueError("Non-finite training values detected.")

        X_transformed = transformer.transform(X_batch)

        model.partial_fit(X_transformed)

        position += len(batch_df)

        if batch_number % 20 == 0:
            print(
                f"  Training progress: {position:,}/{n_train:,}"
            )

        del batch_df, labels, X_batch, X_transformed

        if batch_number % 20 == 0:
            gc.collect()

    if position != n_train:
        raise RuntimeError(
            f"Training count mismatch: {position} vs {n_train}"
        )

    return model, time.time() - start_time


# ============================================================
# 5. FUNCTION: SCORE VALIDATION DATA
# ============================================================

def score_validation(model, nu):

    score_path = OUTPUT_DIR / f"temporary_scores_nu{nu}.dat"
    label_path = OUTPUT_DIR / f"temporary_labels_nu{nu}.dat"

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

        X_transformed = transformer.transform(X_batch)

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

        del batch_df, X_batch, y_batch, X_transformed, batch_scores

        if batch_number % 200 == 0:
            gc.collect()

    if position != n_validation:
        raise RuntimeError(
            f"Validation count mismatch: {position} vs {n_validation}"
        )

    scores.flush()
    labels_map.flush()

    return (
        scores,
        labels_map,
        score_path,
        label_path,
        time.time() - start_time
    )


# ============================================================
# 6. FUNCTION: EVALUATE VALIDATION RESULTS
# ============================================================

def evaluate_validation(scores, labels_map):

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
# 7. RUN NU CONFIGURATIONS
# ============================================================

print("\n" + "=" * 75)
print("STEP 2: RUNNING NU CONFIGURATIONS")
print("=" * 75)

all_results = []

best_result = None
best_model = None

overall_start = time.time()

for nu in NU_CONFIGURATIONS:

    print("\n" + "-" * 75)
    print("TESTING NU:", nu)
    print("-" * 75)

    model, training_time = train_model(nu)

    print("Training time:", round(training_time, 2), "seconds")

    (
        scores,
        labels_map,
        score_path,
        label_path,
        validation_time
    ) = score_validation(model, nu)

    metrics = evaluate_validation(scores, labels_map)

    result = {
        "Configuration": f"NU-{nu}",
        "Nu": nu,
        "RFF_Components": RFF_COMPONENTS,
        "Gamma": GAMMA,
        "Training_Records": n_train,
        "Validation_Records": n_validation,
        "Training_Time_Seconds": training_time,
        "Validation_Time_Seconds": validation_time,
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        **metrics
    }

    all_results.append(result)

    print("\nVALIDATION RESULTS")
    print("Nu:", nu)
    print("Threshold:", metrics["Threshold"])
    print("Accuracy:", round(metrics["Validation_Accuracy"], 6))
    print("Precision:", round(metrics["Validation_Precision"], 6))
    print("Recall:", round(metrics["Validation_Recall"], 6))
    print("F1:", round(metrics["Validation_F1"], 6))
    print("FPR:", round(metrics["Validation_FPR"], 6))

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

        print("\nCurrent best NU:", nu)

    del scores, labels_map
    gc.collect()

    score_path.unlink(missing_ok=True)
    label_path.unlink(missing_ok=True)

    if model is not best_model:
        del model

    gc.collect()


# ============================================================
# 8. SAVE RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 3: SAVING RESULTS")
print("=" * 75)

results_df = pd.DataFrame(all_results)

results_csv = OUTPUT_DIR / "nu_tuning_results.csv"
results_df.to_csv(results_csv, index=False)

best_model_path = OUTPUT_DIR / "best_approximate_ocsvm_model.joblib"

joblib.dump(
    {
        "transformer": transformer,
        "model": best_model
    },
    best_model_path,
    compress=3
)

best_configuration = {
    "Experiment": "A",
    "Algorithm": "RFF-based Approximate One-Class SVM",
    "RFF_Components": RFF_COMPONENTS,
    "Gamma": GAMMA,
    "Selected_Nu": best_result["Nu"],
    "Selection_Basis": (
        "Highest validation recall; validation F1 used as tie-breaker"
    ),
    "Test_Data_Used_During_Tuning": False,
    "Training_Records": n_train,
    "Validation_Records": n_validation,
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
print("EXPERIMENT A OCSVM NU TUNING COMPLETED")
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
print("RFF components:", RFF_COMPONENTS)
print("Selected NU:", best_result["Nu"])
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
print("- All validation records were processed for every NU.")
print("- No sampling was performed.")
print("- Test data was not accessed.")
print("- RFF mapping remains an approximation of the RBF kernel.")
print("- SGDOneClassSVM was trained incrementally.")
print("- Existing experiment results were not overwritten.")

del transformer, best_model
gc.collect()

print("\nNEXT: Review the three NU configurations.")

