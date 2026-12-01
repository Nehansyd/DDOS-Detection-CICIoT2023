
import json
import time
import gc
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

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_DIR / "dataset/experiment_B/processed/train.parquet"
)
VALIDATION_FILE = (
    PROJECT_DIR / "dataset/experiment_B/processed/validation.parquet"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_B/ocsvm_nu_tuning"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

NU_VALUES = [0.01, 0.05, 0.10]

BATCH_SIZE = 10000
TARGET_VALIDATION_FPR = 0.01

RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# 2. VALIDATE INPUT FILES
# ============================================================

print("=" * 75)
print("EXPERIMENT B - APPROXIMATE OCSVM NU TUNING")
print("=" * 75)

for file_path in [TRAIN_FILE, VALIDATION_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {file_path}"
        )

train_file = pq.ParquetFile(TRAIN_FILE)
validation_file = pq.ParquetFile(VALIDATION_FILE)

train_rows = train_file.metadata.num_rows
validation_rows = validation_file.metadata.num_rows

print(f"\nTraining records:   {train_rows:,}")
print(f"Validation records: {validation_rows:,}")
print(f"RFF components:     {RFF_COMPONENTS}")
print(f"Gamma:              {GAMMA}")
print(f"Batch size:         {BATCH_SIZE:,}")
print(f"Nu values:          {NU_VALUES}")

required_columns = FEATURES + ["Label"]

for file_path in [TRAIN_FILE, VALIDATION_FILE]:
    available_columns = pq.ParquetFile(
        file_path
    ).schema.names

    missing = [
        column for column in required_columns
        if column not in available_columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {file_path.name}: {missing}"
        )


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def get_feature_array(batch):
    """Convert a PyArrow batch into a numerical feature array."""

    frame = batch.to_pandas()

    X = frame[FEATURES].to_numpy(dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite feature values detected. "
            "Check the preprocessing output."
        )

    return frame, X


def calculate_metrics(tp, fp, tn, fn):
    """Calculate binary classification metrics."""

    total = tp + fp + tn + fn

    accuracy = (tp + tn) / total if total else 0.0

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    return {
        "Validation_Accuracy": accuracy,
        "Validation_Precision": precision,
        "Validation_Recall": recall,
        "Validation_F1": f1,
        "Validation_FPR": fpr,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)
    }


# ============================================================
# 4. TRAIN AND VALIDATE EACH NU CONFIGURATION
# ============================================================

all_results = []
best_recall = -1.0
best_f1 = -1.0
best_model_package = None
best_configuration = None

for nu_value in NU_VALUES:

    print("\n" + "=" * 75)
    print(f"STARTING OCSVM WITH NU = {nu_value}")
    print("=" * 75)

    config_start = time.time()

    # --------------------------------------------------------
    # 4A. INITIALIZE RFF AND SGD ONE-CLASS SVM
    # --------------------------------------------------------

    rff = RBFSampler(
        gamma=GAMMA,
        n_components=RFF_COMPONENTS,
        random_state=RANDOM_STATE
    )

    model = SGDOneClassSVM(
        nu=nu_value,
        random_state=RANDOM_STATE,
        shuffle=False,
        learning_rate="optimal",
        fit_intercept=True,
        average=False
    )

    # --------------------------------------------------------
    # 4B. INCREMENTAL TRAINING
    # --------------------------------------------------------

    print("\nTraining using all benign training records...")

    training_start = time.time()

    first_batch = True
    training_records_processed = 0

    for batch in train_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_columns
    ):

        frame, X = get_feature_array(batch)

        labels = frame["Label"].to_numpy()

        if not np.all(labels == 0):
            raise ValueError(
                "Experiment B training data contains attack records. "
                "Expected benign-only training."
            )

        if first_batch:
            rff.fit(X)
            first_batch = False

        X_rff = rff.transform(X)

        model.partial_fit(X_rff)

        training_records_processed += len(X)

        if training_records_processed % 100000 == 0:
            print(
                f"Training processed: "
                f"{training_records_processed:,} records"
            )

        del frame, X, X_rff, labels, batch

    if training_records_processed != train_rows:
        raise RuntimeError(
            "Training record count mismatch: "
            f"{training_records_processed:,} processed, "
            f"{train_rows:,} expected."
        )

    training_time = time.time() - training_start

    print(
        f"\nTraining completed: "
        f"{training_records_processed:,} records"
    )
    print(f"Training time: {training_time:.2f} seconds")

    # --------------------------------------------------------
    # 4C. VALIDATION SCORING
    # First pass: collect all scores and benign scores.
    # --------------------------------------------------------

    print("\nScoring all validation records...")

    validation_start = time.time()

    score_file = (
        OUTPUT_DIR / f"temporary_validation_scores_nu_{nu_value}.dat"
    )

    validation_scores = np.memmap(
        score_file,
        dtype="float32",
        mode="w+",
        shape=(validation_rows,)
    )

    benign_scores_list = []
    position = 0

    for batch in validation_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_columns
    ):

        frame, X = get_feature_array(batch)

        labels = frame["Label"].to_numpy()

        X_rff = rff.transform(X)

        # Higher anomaly score = more anomalous.
        anomaly_scores = -model.decision_function(X_rff)

        batch_length = len(X)

        validation_scores[
            position:position + batch_length
        ] = anomaly_scores.astype(np.float32)

        benign_scores = anomaly_scores[labels == 0]

        if len(benign_scores) > 0:
            benign_scores_list.append(
                benign_scores.astype(np.float32)
            )

        position += batch_length

        if position % 1000000 < BATCH_SIZE:
            print(
                f"Validation scored: {position:,} records"
            )

        del frame, X, X_rff, labels
        del anomaly_scores, benign_scores, batch

    validation_scores.flush()

    if position != validation_rows:
        raise RuntimeError(
            "Validation record count mismatch: "
            f"{position:,} processed, "
            f"{validation_rows:,} expected."
        )

    if not benign_scores_list:
        raise RuntimeError(
            "No benign validation records were found."
        )

    benign_validation_scores = np.concatenate(
        benign_scores_list
    )

    # --------------------------------------------------------
    # 4D. CALIBRATE THRESHOLD
    # --------------------------------------------------------

    threshold = float(
        np.percentile(
            benign_validation_scores,
            100 * (1 - TARGET_VALIDATION_FPR)
        )
    )

    print(f"\nCalibrated threshold: {threshold:.12f}")
    print(
        f"Benign validation records: "
        f"{len(benign_validation_scores):,}"
    )

    # --------------------------------------------------------
    # 4E. CALCULATE VALIDATION METRICS
    # Second pass: compare saved scores with actual labels.
    # --------------------------------------------------------

    print("\nCalculating validation metrics...")

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    position = 0

    for batch in validation_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["Label"]
    ):

        labels = batch.column(
            batch.schema.get_field_index("Label")
        ).to_numpy()

        batch_length = len(labels)

        scores = np.asarray(
            validation_scores[
                position:position + batch_length
            ]
        )

        predictions = scores > threshold

        actual_attack = labels == 1
        actual_benign = labels == 0

        tp += int(np.sum(predictions & actual_attack))
        fp += int(np.sum(predictions & actual_benign))
        tn += int(np.sum((~predictions) & actual_benign))
        fn += int(np.sum((~predictions) & actual_attack))

        position += batch_length

        del labels, scores, predictions
        del actual_attack, actual_benign, batch

    if position != validation_rows:
        raise RuntimeError(
            "Validation metric record count mismatch."
        )

    metrics = calculate_metrics(tp, fp, tn, fn)

    validation_time = time.time() - validation_start
    total_config_time = time.time() - config_start

    result = {
        "Configuration": f"RFF-{RFF_COMPONENTS}-NU-{nu_value}",
        "RFF_Components": RFF_COMPONENTS,
        "Nu": nu_value,
        "Gamma": GAMMA,
        "Threshold": threshold,
        **metrics,
        "Training_Time_Seconds": training_time,
        "Validation_Time_Seconds": validation_time,
        "Total_Time_Seconds": total_config_time
    }

    all_results.append(result)

    print("\nVALIDATION RESULTS")
    print("-" * 55)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"Threshold: {threshold:.12f}")

    # --------------------------------------------------------
    # 4F. SAVE BEST CONFIGURATION IN MEMORY
    # --------------------------------------------------------

    if (
        metrics["Validation_Recall"] > best_recall
        or (
            metrics["Validation_Recall"] == best_recall
            and metrics["Validation_F1"] > best_f1
        )
    ):

        best_recall = metrics["Validation_Recall"]
        best_f1 = metrics["Validation_F1"]

        best_model_package = {
            "rff": rff,
            "model": model
        }

        best_configuration = result.copy()

    # --------------------------------------------------------
    # 4G. CLEAN UP TEMPORARY VALIDATION SCORES
    # --------------------------------------------------------

    del validation_scores
    del benign_scores_list
    del benign_validation_scores
    del rff
    del model

    gc.collect()

    if score_file.exists():
        score_file.unlink()

    print(
        f"\nNU {nu_value} completed in "
        f"{total_config_time:.2f} seconds."
    )


# ============================================================
# 5. SAVE TUNING RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_path = OUTPUT_DIR / "nu_tuning_results.csv"

results_df.to_csv(results_path, index=False)

# ------------------------------------------------------------
# SAVE BEST MODEL
# ------------------------------------------------------------

model_path = (
    OUTPUT_DIR / "best_approximate_ocsvm_model.joblib"
)

joblib.dump(
    best_model_package,
    model_path,
    compress=3
)

# ------------------------------------------------------------
# SAVE BEST CONFIGURATION
# ------------------------------------------------------------

configuration_path = (
    OUTPUT_DIR / "best_configuration.json"
)

with open(configuration_path, "w") as file:
    json.dump(
        best_configuration,
        file,
        indent=4
    )


# ============================================================
# 6. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT B APPROXIMATE OCSVM NU TUNING COMPLETED")
print("=" * 75)

print("\nTUNING COMPARISON")

print(
    results_df[
        [
            "Configuration",
            "Nu",
            "Validation_Recall",
            "Validation_F1",
            "Validation_FPR",
            "Training_Time_Seconds",
            "Validation_Time_Seconds"
        ]
    ].to_string(index=False)
)

print("\nBEST CONFIGURATION")

print(f"RFF components: {RFF_COMPONENTS}")
print(f"Nu: {best_configuration['Nu']}")
print(f"Gamma: {GAMMA}")

print(
    "Validation recall: "
    f"{best_configuration['Validation_Recall']:.6f}"
)

print(
    "Validation F1: "
    f"{best_configuration['Validation_F1']:.6f}"
)

print(
    "Validation FPR: "
    f"{best_configuration['Validation_FPR']:.6f}"
)

print(
    "Threshold: "
    f"{best_configuration['Threshold']:.12f}"
)

print("\nSAVED FILES")

print(results_path)
print(model_path)
print(configuration_path)

print("\nIMPORTANT:")
print("- All benign training records were processed.")
print("- All validation records were processed.")
print("- No sampling was performed.")
print("- Test data was not accessed.")
print("- RFF uses an approximate RBF kernel mapping.")
print("- SGDOneClassSVM was trained incrementally.")
print("- Previous experiment results were not overwritten.")

print("\n" + "=" * 75)

