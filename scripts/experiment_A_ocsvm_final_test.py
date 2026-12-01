
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import roc_auc_score, average_precision_score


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

MODEL_PATH = (
    PROJECT_DIR
    / "results/experiment_A/ocsvm_nu_tuning/"
    / "best_approximate_ocsvm_model.joblib"
)

CONFIG_PATH = (
    PROJECT_DIR
    / "results/experiment_A/ocsvm_nu_tuning/"
    / "best_configuration.json"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results/experiment_A/ocsvm_final_test"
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

RFF_COMPONENTS = 1024
NU = 0.01
GAMMA = 1.0 / len(FEATURES)

BATCH_SIZE = 10000
TARGET_VALIDATION_FPR = 0.01


# ============================================================
# 2. CHECK FILES AND OUTPUT DIRECTORY
# ============================================================

print("=" * 75)
print("EXPERIMENT A - TUNED APPROXIMATE OCSVM FINAL TEST")
print("=" * 75)

required_paths = [
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    MODEL_PATH,
    CONFIG_PATH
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

# Verify dataset columns.
required_columns = FEATURES + METADATA_COLUMNS

for parquet_file, name in [
    (train_file, "Training"),
    (validation_file, "Validation"),
    (test_file, "Test")
]:

    available = parquet_file.schema.names

    missing = [
        column for column in required_columns
        if column not in available
    ]

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )


# ============================================================
# 3. LOAD SELECTED CONFIGURATION AND MODEL
# ============================================================

print("\nLoading selected OCSVM configuration...")

with open(CONFIG_PATH, "r") as file:
    selected_configuration = json.load(file)

print(json.dumps(selected_configuration, indent=4))

print("\nLoading fitted RFF + SGDOneClassSVM package...")

model_package = joblib.load(MODEL_PATH)

if not isinstance(model_package, dict):
    raise TypeError("Expected a dictionary model package.")

if not {"transformer", "model"}.issubset(
    model_package.keys()
):
    raise ValueError(
        "Model package must contain 'transformer' and 'model'."
    )

transformer = model_package["transformer"]
model = model_package["model"]

if transformer.n_components != RFF_COMPONENTS:
    raise ValueError(
        f"Expected {RFF_COMPONENTS} RFF components, "
        f"found {transformer.n_components}."
    )

if not np.isclose(transformer.gamma, GAMMA):
    raise ValueError(
        f"Unexpected RFF gamma: {transformer.gamma}"
    )

if not np.isclose(model.nu, NU):
    raise ValueError(
        f"Expected nu={NU}, found {model.nu}."
    )

print("Fitted transformer loaded:", type(transformer))
print("Fitted model loaded:", type(model))
print("RFF components:", transformer.n_components)
print("Nu:", model.nu)
print("Gamma:", transformer.gamma)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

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


def calculate_anomaly_scores(X):

    X_rff = transformer.transform(X)

    # Higher anomaly score means more anomalous.
    scores = -model.decision_function(X_rff)

    del X_rff

    return scores.astype(np.float32)


def calculate_metrics(tp, fp, tn, fn):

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
# 5. SCORE ALL VALIDATION RECORDS
# ============================================================

print("\n" + "=" * 75)
print("STEP 1 - VALIDATION SCORING")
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

    scores = calculate_anomaly_scores(X)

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
        f"Validation record count mismatch: "
        f"{position:,} vs {n_validation:,}"
    )

validation_scores.flush()
validation_labels.flush()

validation_scoring_time = time.time() - validation_start

print("\nAll validation records processed.")
print(
    "Validation scoring time:",
    round(validation_scoring_time, 2),
    "seconds"
)


# ============================================================
# 6. CALIBRATE THRESHOLD USING BENIGN VALIDATION SCORES
# ============================================================

print("\n" + "=" * 75)
print("STEP 2 - THRESHOLD CALIBRATION")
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

print(
    "Benign validation records:",
    len(benign_validation_scores)
)

print("Target validation FPR:", TARGET_VALIDATION_FPR)
print("Actual validation FPR:", actual_validation_fpr)
print("Calibrated threshold:", threshold)

del benign_mask, benign_validation_scores
gc.collect()


# ============================================================
# 7. CALCULATE VALIDATION METRICS
# ============================================================

print("\nCalculating validation classification metrics...")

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

    predictions = scores >= threshold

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

validation_metrics = calculate_metrics(
    validation_tp,
    validation_fp,
    validation_tn,
    validation_fn
)

print("\nVALIDATION METRICS")

for key, value in validation_metrics.items():
    print(f"{key}: {value}")

# Release validation memory maps.
del validation_scores, validation_labels
gc.collect()

validation_scores_path.unlink(missing_ok=True)
validation_labels_path.unlink(missing_ok=True)


# ============================================================
# 8. PREPARE TEST EVALUATION
# ============================================================

print("\n" + "=" * 75)
print("STEP 3 - FINAL TEST EVALUATION")
print("=" * 75)

test_output_path = (
    OUTPUT_DIR / "test_ocsvm_scores.parquet"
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
# 9. SCORE ALL TEST RECORDS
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

    scores = calculate_anomaly_scores(X)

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

    output_frame["Anomaly_Score"] = scores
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
# 10. CALCULATE TEST CLASSIFICATION METRICS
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

test_metrics = calculate_metrics(
    test_tp,
    test_fp,
    test_tn,
    test_fn
)


# ============================================================
# 11. CALCULATE ROC-AUC AND PR-AUC
# ============================================================

print("\nCalculating ROC-AUC and PR-AUC...")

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
    "Algorithm": "RFF-based Approximate One-Class SVM",
    "RFF_Components": RFF_COMPONENTS,
    "Nu": NU,
    "Gamma": GAMMA,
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
# 12. CATEGORY-WISE METRICS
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
# 13. SAVE CONFUSION MATRIX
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
# 14. SAVE FINAL METRICS AND CONFIGURATION
# ============================================================

pd.DataFrame(
    [test_metrics]
).to_csv(
    OUTPUT_DIR / "ocsvm_final_metrics.csv",
    index=False
)

with open(
    OUTPUT_DIR / "ocsvm_final_metrics.json",
    "w"
) as file:

    json.dump(
        test_metrics,
        file,
        indent=4
    )

configuration = {
    "Experiment": "A",
    "Algorithm": "RFF-based Approximate One-Class SVM",
    "Methodology": (
        "Random Fourier Features approximate RBF kernel mapping "
        "followed by incrementally trained SGDOneClassSVM. "
        "The fitted model is loaded without retraining."
    ),
    "Training_Records": n_train,
    "Validation_Records": n_validation,
    "Test_Records": n_test,
    "Features": FEATURES,
    "Number_of_Features": len(FEATURES),
    "RFF_Components": RFF_COMPONENTS,
    "Nu": NU,
    "Gamma": GAMMA,
    "Target_Validation_FPR": TARGET_VALIDATION_FPR,
    "Threshold": threshold,
    "Validation_Metrics": validation_metrics,
    "Test_Metrics": test_metrics,
    "Test_Data_Used_For_Tuning": False,
    "Sampling_Performed": False,
    "All_Validation_Records_Processed": True,
    "All_Test_Records_Processed": True
}

with open(
    OUTPUT_DIR / "ocsvm_configuration.json",
    "w"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ============================================================
# 15. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT A - APPROXIMATE OCSVM FINAL TEST COMPLETED")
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
# 16. CLEANUP
# ============================================================

del (
    test_scores,
    test_labels,
    test_predictions,
    transformer,
    model,
    model_package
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
print("- The selected fitted RFF transformer was reused.")
print("- The selected fitted SGDOneClassSVM was reused.")
print("- No retraining was performed.")
print("- All validation records were processed.")
print("- All test records were processed.")
print("- No sampling was performed.")
print("- Test data was not used for threshold calibration.")
print("- Previous experiment results were not overwritten.")

print("\n" + "=" * 75)
print("EVALUATION FINISHED SUCCESSFULLY")
print("=" * 75)

