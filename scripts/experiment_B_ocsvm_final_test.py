
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

VALIDATION_FILE = (
    PROJECT_DIR / "dataset/experiment_B/processed/validation.parquet"
)
TEST_FILE = (
    PROJECT_DIR / "dataset/experiment_B/processed/test.parquet"
)

MODEL_FILE = (
    PROJECT_DIR
    / "results/experiment_B/ocsvm_nu_tuning/"
    / "best_approximate_ocsvm_model.joblib"
)

CONFIG_FILE = (
    PROJECT_DIR
    / "results/experiment_B/ocsvm_nu_tuning/"
    / "best_configuration.json"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_B/ocsvm_final_test"
)

BATCH_SIZE = 20000
TARGET_VALIDATION_FPR = 0.01
RANDOM_SEED = 42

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

REQUIRED_COLUMNS = FEATURES + ["Label", "Attack_Category"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_header(message):
    print("\n" + "=" * 70)
    print(message)
    print("=" * 70, flush=True)


def print_progress(stage, processed, total):
    percentage = (processed / total * 100) if total else 100
    print(
        f"{stage}: {processed:,} / {total:,} "
        f"records ({percentage:.2f}%)",
        flush=True,
    )


def validate_input_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    parquet_file = pq.ParquetFile(path)
    available = set(parquet_file.schema.names)

    missing = [column for column in REQUIRED_COLUMNS if column not in available]

    if missing:
        raise ValueError(
            f"Missing required columns in {path.name}: {missing}"
        )

    return parquet_file, parquet_file.metadata.num_rows


def prepare_features(batch):
    frame = batch.select(FEATURES).to_pandas()

    X = frame.to_numpy(dtype=np.float32, copy=True)

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite values found in processed dataset. "
            "Stopping to avoid silently changing the data."
        )

    return X


def calculate_scores(X, transformer, model):
    transformed = transformer.transform(X)
    decision_values = model.decision_function(transformed)

    # Higher values represent more anomalous observations.
    return -np.asarray(decision_values, dtype=np.float64).reshape(-1)


def calculate_category_metrics(category_counts):
    rows = []

    for category, counts in sorted(category_counts.items()):
        tp = counts["TP"]
        fp = counts["FP"]
        tn = counts["TN"]
        fn = counts["FN"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        fpr = fp / (fp + tn) if fp + tn else 0.0

        rows.append({
            "Attack_Category": category,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "FPR": fpr,
            "Total_Records": tp + fp + tn + fn,
        })

    return pd.DataFrame(rows)


# ============================================================
# 3. START AND SAFETY CHECKS
# ============================================================

def main():
    start_time = time.perf_counter()

    print_header("EXPERIMENT B - APPROXIMATE OCSVM FINAL TEST")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "No existing results were overwritten. "
            "Choose a new output folder before running again."
        )

    for path in [MODEL_FILE, CONFIG_FILE, VALIDATION_FILE, TEST_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    validation_pf, validation_total = validate_input_file(VALIDATION_FILE)
    test_pf, test_total = validate_input_file(TEST_FILE)

    print(f"Validation records: {validation_total:,}")
    print(f"Test records:       {test_total:,}")
    print(f"Features:           {len(FEATURES)}")
    print(f"Batch size:         {BATCH_SIZE:,}")

    # ========================================================
    # 4. LOAD AND VERIFY THE SAVED MODEL
    # ========================================================

    print_header("LOADING SELECTED OCSVM MODEL")

    with open(CONFIG_FILE, "r") as file:
        saved_config = json.load(file)

    package = joblib.load(MODEL_FILE)

    if not isinstance(package, dict):
        raise TypeError("Saved model package is not a dictionary.")

    if "rff" not in package or "model" not in package:
        raise KeyError(
            "Expected saved model package keys: 'rff' and 'model'."
        )

    transformer = package["rff"]
    model = package["model"]

    if transformer.n_components != 1024:
        raise ValueError(
            f"Expected 1024 RFF components, found "
            f"{transformer.n_components}."
        )

    if not np.isclose(transformer.gamma, 1 / 39):
        raise ValueError(
            f"Unexpected RFF gamma: {transformer.gamma}"
        )

    if not np.isclose(model.nu, 0.01):
        raise ValueError(f"Expected nu=0.01, found {model.nu}")

    if len(model.coef_.reshape(-1)) != 1024:
        raise ValueError("Unexpected model coefficient dimension.")

    print("Saved model loaded successfully.")
    print("Model type: SGDOneClassSVM")
    print("Transformer: RBFSampler")
    print(f"RFF components: {transformer.n_components}")
    print(f"Gamma: {transformer.gamma}")
    print(f"Nu: {model.nu}")
    print("Model verification: PASSED")

    # ========================================================
    # 5. VALIDATION - CALIBRATE THRESHOLD
    # ========================================================

    print_header("VALIDATION - CALIBRATING THRESHOLD")

    benign_validation_scores = []
    validation_benign_count = 0
    validation_attack_count = 0
    validation_processed = 0

    for batch in validation_pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=REQUIRED_COLUMNS,
    ):
        X = prepare_features(batch)
        labels = np.asarray(batch.column("Label").to_numpy()).astype(
            np.int8, copy=False
        )

        scores = calculate_scores(X, transformer, model)

        if len(scores) != len(labels):
            raise RuntimeError("Validation score count mismatch.")

        benign_mask = labels == 0
        attack_mask = labels == 1

        if np.any(~(benign_mask | attack_mask)):
            raise ValueError("Unexpected label found in validation data.")

        benign_validation_scores.extend(scores[benign_mask].tolist())

        validation_benign_count += int(benign_mask.sum())
        validation_attack_count += int(attack_mask.sum())
        validation_processed += len(labels)

        print_progress(
            "Validation scoring",
            validation_processed,
            validation_total,
        )

    if validation_processed != validation_total:
        raise RuntimeError("Not all validation records were processed.")

    if validation_benign_count == 0:
        raise ValueError("No benign validation records found.")

    benign_validation_scores = np.asarray(
        benign_validation_scores,
        dtype=np.float64,
    )

    threshold = float(
        np.quantile(
            benign_validation_scores,
            1 - TARGET_VALIDATION_FPR,
        )
    )

    validation_fpr = float(
        np.mean(benign_validation_scores > threshold)
    )

    print("\nValidation calibration completed.")
    print(f"Benign validation records: {validation_benign_count:,}")
    print(f"Attack validation records: {validation_attack_count:,}")
    print(f"Target validation FPR:     {TARGET_VALIDATION_FPR:.4%}")
    print(f"Calibrated threshold:      {threshold:.15f}")
    print(f"Actual validation FPR:     {validation_fpr:.6%}")

    # ========================================================
    # 6. PREPARE TEST OUTPUT STORAGE
    # ========================================================

    print_header("PREPARING FULL TEST EVALUATION")

    scores_path = OUTPUT_DIR / "test_scores.dat"
    labels_path = OUTPUT_DIR / "test_labels.dat"

    test_scores = np.memmap(
        scores_path,
        dtype=np.float64,
        mode="w+",
        shape=(test_total,),
    )

    test_labels = np.memmap(
        labels_path,
        dtype=np.int8,
        mode="w+",
        shape=(test_total,),
    )

    category_counts = {}

    writer = None
    processed = 0

    # ========================================================
    # 7. TEST - SCORE EVERY TEST RECORD
    # ========================================================

    print_header("TEST - PROCESSING ALL TEST RECORDS")

    for batch in test_pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=REQUIRED_COLUMNS,
    ):
        X = prepare_features(batch)

        labels = np.asarray(batch.column("Label").to_numpy()).astype(
            np.int8, copy=False
        )

        categories = np.asarray(
            batch.column("Attack_Category").to_pylist(),
            dtype=object,
        )

        if np.any(~((labels == 0) | (labels == 1))):
            raise ValueError("Unexpected label found in test data.")

        scores = calculate_scores(X, transformer, model)
        predictions = (scores > threshold).astype(np.int8)

        batch_length = len(labels)
        end = processed + batch_length

        if end > test_total:
            raise RuntimeError("More test records than expected.")

        test_scores[processed:end] = scores
        test_labels[processed:end] = labels

        # Category-wise confusion counts.
        for category in pd.unique(categories):
            mask = categories == category
            category_labels = labels[mask]
            category_predictions = predictions[mask]

            tp = int(np.sum((category_labels == 1) & (category_predictions == 1)))
            fp = int(np.sum((category_labels == 0) & (category_predictions == 1)))
            tn = int(np.sum((category_labels == 0) & (category_predictions == 0)))
            fn = int(np.sum((category_labels == 1) & (category_predictions == 0)))

            if category not in category_counts:
                category_counts[category] = {
                    "TP": 0, "FP": 0, "TN": 0, "FN": 0
                }

            category_counts[category]["TP"] += tp
            category_counts[category]["FP"] += fp
            category_counts[category]["TN"] += tn
            category_counts[category]["FN"] += fn

        # Save each test batch to Parquet immediately.
        output_table = pa.table({
            "Attack_Category": pa.array(categories.tolist()),
            "Label": pa.array(labels),
            "Anomaly_Score": pa.array(scores),
            "Prediction": pa.array(predictions),
        })

        if writer is None:
            writer = pq.ParquetWriter(
                OUTPUT_DIR / "test_ocsvm_scores.parquet",
                output_table.schema,
                compression="snappy",
            )

        writer.write_table(output_table)

        processed = end

        print_progress(
            "Test scoring",
            processed,
            test_total,
        )

    if writer is not None:
        writer.close()

    test_scores.flush()
    test_labels.flush()

    if processed != test_total:
        raise RuntimeError(
            f"Test record mismatch: processed {processed:,}, "
            f"expected {test_total:,}."
        )

    # ========================================================
    # 8. FINAL TEST METRICS
    # ========================================================

    print_header("CALCULATING FINAL TEST METRICS")

    predictions = np.asarray(test_scores > threshold, dtype=np.int8)
    y_true = np.asarray(test_labels)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(
        y_true, predictions, zero_division=0
    )
    recall = recall_score(
        y_true, predictions, zero_division=0
    )
    f1 = f1_score(
        y_true, predictions, zero_division=0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    print("Calculating ROC-AUC...")
    roc_auc = roc_auc_score(y_true, test_scores)

    print("Calculating PR-AUC...")
    pr_auc = average_precision_score(y_true, test_scores)

    # ========================================================
    # 9. SAVE CATEGORY-WISE METRICS
    # ========================================================

    category_df = calculate_category_metrics(category_counts)

    category_df.to_csv(
        OUTPUT_DIR / "category_wise_metrics.csv",
        index=False,
    )

    confusion_df = pd.DataFrame(
        [
            {"Actual": "Benign", "Predicted": "Benign", "Count": int(tn)},
            {"Actual": "Benign", "Predicted": "Attack", "Count": int(fp)},
            {"Actual": "Attack", "Predicted": "Benign", "Count": int(fn)},
            {"Actual": "Attack", "Predicted": "Attack", "Count": int(tp)},
        ]
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv",
        index=False,
    )

    # ========================================================
    # 10. SAVE METRICS AND CONFIGURATION
    # ========================================================

    elapsed = time.perf_counter() - start_time

    metrics = {
        "Experiment": "B",
        "Model": "Approximate RFF-SGD One-Class SVM",
        "Test_Records": int(test_total),
        "Benign_Test_Records": int(tn + fp),
        "Attack_Test_Records": int(tp + fn),
        "Features": len(FEATURES),
        "Sampling_Used": False,
        "RFF_Components": int(transformer.n_components),
        "Gamma": float(transformer.gamma),
        "Nu": float(model.nu),
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Threshold": threshold,
        "Validation_Benign_Records": validation_benign_count,
        "Validation_Attack_Records": validation_attack_count,
        "Actual_Validation_FPR": validation_fpr,
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1_Score": float(f1),
        "FPR": float(fpr),
        "ROC_AUC": float(roc_auc),
        "PR_AUC": float(pr_auc),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Elapsed_Time_Seconds": float(elapsed),
    }

    configuration = {
        "Experiment": "B",
        "Model": "Approximate RFF-SGD One-Class SVM",
        "Model_File": str(MODEL_FILE.relative_to(PROJECT_DIR)),
        "Configuration_File": str(CONFIG_FILE.relative_to(PROJECT_DIR)),
        "RFF_Components": int(transformer.n_components),
        "Nu": float(model.nu),
        "Gamma": float(transformer.gamma),
        "Feature_Count": len(FEATURES),
        "Feature_Order": FEATURES,
        "Batch_Size": BATCH_SIZE,
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Threshold": threshold,
        "Validation_FPR": validation_fpr,
        "Sampling_Used": False,
        "Approximate_RBF_Kernel": True,
        "Incremental_SGD_Training": True,
        "Test_Records_Processed": processed,
        "Original_Tuning_Configuration": saved_config,
    }

    with open(
        OUTPUT_DIR / "ocsvm_final_metrics.json", "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "ocsvm_final_metrics.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "ocsvm_configuration.json", "w"
    ) as file:
        json.dump(configuration, file, indent=4)

    # Close memory-mapped arrays before removing temporary files.
    del test_scores
    del test_labels
    del predictions
    del y_true

    scores_path.unlink(missing_ok=True)
    labels_path.unlink(missing_ok=True)

    # ========================================================
    # 11. PRINT FINAL RESULTS
    # ========================================================

    print_header("EXPERIMENT B OCSVM FINAL TEST RESULTS")

    print(json.dumps(metrics, indent=4))

    print_header("SAVED OUTPUT FILES")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"{path.name}")

    print_header("EXPERIMENT B OCSVM FINAL TEST COMPLETED")


if __name__ == "__main__":
    main()
