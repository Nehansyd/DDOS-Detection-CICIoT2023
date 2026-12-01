
import json
import time
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.ensemble import IsolationForest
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
# EXPERIMENT B — ISOLATION FOREST FINAL TEST
# Selected model: 100 trees, max_samples=1.0
# All validation and test records are processed.
# No retraining. No sampling.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "dataset/experiment_B/processed/train.parquet"
VALIDATION_FILE = ROOT / "dataset/experiment_B/processed/validation.parquet"
TEST_FILE = ROOT / "dataset/experiment_B/processed/test.parquet"

MODEL_FILE = (
    ROOT / "results/experiment_B/isolation_forest_tuning/"
    "best_isolation_forest_model.joblib"
)

OUTPUT = ROOT / "results/experiment_B/isolation_forest_final_test"

BATCH_SIZE = 20000
TARGET_VALIDATION_FPR = 0.01
EXPECTED_TRAINING_ROWS = 769553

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

OUTPUT.mkdir(parents=True, exist_ok=True)

METRICS_FILE = OUTPUT / "isolation_forest_final_metrics.json"
CONFIG_FILE = OUTPUT / "isolation_forest_configuration.json"
CONFUSION_FILE = OUTPUT / "confusion_matrix.csv"
CATEGORY_FILE = OUTPUT / "category_wise_metrics.csv"
TEST_SCORES_FILE = OUTPUT / "test_anomaly_scores.parquet"
TEST_LABELS_FILE = OUTPUT / "test_labels.npy"
TEST_SCORE_ARRAY_FILE = OUTPUT / "test_scores.npy"

# Protect existing completed outputs.
if any(p.exists() for p in [
    METRICS_FILE,
    CONFIG_FILE,
    CONFUSION_FILE,
    CATEGORY_FILE,
    TEST_SCORES_FILE,
    TEST_LABELS_FILE,
    TEST_SCORE_ARRAY_FILE,
]):
    raise FileExistsError(
        f"Output files already exist in {OUTPUT}. "
        "Preserve existing results and use a new output directory."
    )


def log(message):
    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}",
        flush=True,
    )


def get_model(loaded):
    if isinstance(loaded, IsolationForest):
        return loaded

    if isinstance(loaded, dict):
        for key in [
            "model",
            "best_model",
            "isolation_forest_model",
            "estimator",
        ]:
            candidate = loaded.get(key)
            if isinstance(candidate, IsolationForest):
                return candidate

        for value in loaded.values():
            if isinstance(value, IsolationForest):
                return value

    raise TypeError(
        "Could not find an IsolationForest model in the saved file."
    )


def row_count(path):
    return pq.ParquetFile(path).metadata.num_rows


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    log("Loading selected Isolation Forest model.")

    loaded = joblib.load(MODEL_FILE)
    model = get_model(loaded)

    log(f"Trees: {model.n_estimators}")
    log(f"max_samples setting: {model.max_samples}")
    log(f"Actual samples per tree: {model.max_samples_}")
    log(f"Features: {model.n_features_in_}")

    if model.n_estimators != 100:
        raise ValueError(
            f"Expected 100 trees, found {model.n_estimators}."
        )

    if model.n_features_in_ != len(FEATURES):
        raise ValueError("Feature count does not match 39 features.")

    if model.max_samples != 1.0:
        raise ValueError(
            f"Expected max_samples=1.0, found {model.max_samples}."
        )

    if model.max_samples_ != EXPECTED_TRAINING_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TRAINING_ROWS} samples per tree, "
            f"found {model.max_samples_}."
        )

    if not model.estimators_samples_:
        raise ValueError("Could not verify tree training samples.")

    for tree_number, sample_ids in enumerate(model.estimators_samples_):
        if len(sample_ids) != EXPECTED_TRAINING_ROWS:
            raise ValueError(
                f"Tree {tree_number} has {len(sample_ids)} samples."
            )

    log("Model configuration verification passed.")

    return model


def score_batch(model, frame):
    X = frame[FEATURES].to_numpy(dtype=np.float32)
    return -model.score_samples(X)


def calibrate_threshold(model):
    log("Starting validation threshold calibration.")

    total = row_count(VALIDATION_FILE)
    position = 0
    benign_scores = []

    parquet_file = pq.ParquetFile(VALIDATION_FILE)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label"],
    ):
        frame = batch.to_pandas()

        scores = score_batch(model, frame)
        labels = frame["Label"].to_numpy(dtype=np.int8)

        benign_scores.extend(scores[labels == 0].tolist())

        position += len(frame)

        log(f"Validation processed: {position:,}/{total:,}")

        del frame, scores, labels, batch
        gc.collect()

    benign_scores = np.asarray(benign_scores, dtype=np.float64)

    if len(benign_scores) == 0:
        raise RuntimeError("No benign validation records found.")

    threshold = float(
        np.quantile(
            benign_scores,
            1.0 - TARGET_VALIDATION_FPR,
            method="linear",
        )
    )

    validation_fpr = float(np.mean(benign_scores >= threshold))

    log(f"Benign validation records: {len(benign_scores):,}")
    log(f"Selected threshold: {threshold:.12f}")
    log(f"Actual validation FPR: {validation_fpr:.8f}")

    del benign_scores
    gc.collect()

    return threshold, validation_fpr


def evaluate_test(model, threshold):
    log("Starting final test evaluation.")

    total = row_count(TEST_FILE)

    score_array = np.lib.format.open_memmap(
        TEST_SCORE_ARRAY_FILE,
        mode="w+",
        dtype=np.float64,
        shape=(total,),
    )

    label_array = np.lib.format.open_memmap(
        TEST_LABELS_FILE,
        mode="w+",
        dtype=np.int8,
        shape=(total,),
    )

    category_counts = {}

    tn = fp = fn = tp = 0
    position = 0
    writer = None

    parquet_file = pq.ParquetFile(TEST_FILE)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + ["Label", "Attack_Category"],
    ):
        frame = batch.to_pandas()

        scores = score_batch(model, frame)
        labels = frame["Label"].to_numpy(dtype=np.int8)
        categories = frame["Attack_Category"].astype(str).to_numpy()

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
            "Anomaly_Score": scores,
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

        log(f"Test processed: {position:,}/{total:,}")

        del frame, scores, labels, categories
        del predictions, result_frame, table, batch
        gc.collect()

    if writer is not None:
        writer.close()

    if position != total:
        raise RuntimeError("Test record count mismatch.")

    score_array.flush()
    label_array.flush()

    log("Calculating final evaluation metrics.")

    labels = np.asarray(label_array)
    scores = np.asarray(score_array)
    predictions = (scores >= threshold).astype(np.int8)

    metrics = {
        "Experiment": "B",
        "Algorithm": "Isolation Forest",
        "Trees": int(model.n_estimators),
        "Max_Samples": str(model.max_samples),
        "Actual_Samples_Per_Tree": int(model.max_samples_),
        "Training_Records_Per_Tree": EXPECTED_TRAINING_ROWS,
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

    return metrics


def main():
    start = time.time()

    log("EXPERIMENT B — ISOLATION FOREST FINAL TEST")
    log("No retraining. No sampling. Test used only for final evaluation.")

    model = load_model()

    threshold, validation_fpr = calibrate_threshold(model)

    metrics = evaluate_test(model, threshold)

    metrics["Actual_Validation_FPR"] = validation_fpr
    metrics["Elapsed_Seconds"] = float(time.time() - start)

    config = {
        "Experiment": "B",
        "Algorithm": "Isolation Forest",
        "Model_File": str(MODEL_FILE),
        "Trees": int(model.n_estimators),
        "Max_Samples": str(model.max_samples),
        "Actual_Samples_Per_Tree": int(model.max_samples_),
        "Training_Records_Per_Tree": EXPECTED_TRAINING_ROWS,
        "Features": FEATURES,
        "Feature_Count": len(FEATURES),
        "Threshold_Calibration": (
            "99th percentile of benign validation anomaly scores"
        ),
        "Target_Validation_FPR": TARGET_VALIDATION_FPR,
        "Actual_Validation_FPR": validation_fpr,
        "All_Validation_Records_Processed": True,
        "All_Test_Records_Processed": True,
        "Sampling": False,
        "Retraining": False,
    }

    with open(CONFIG_FILE, "w") as file:
        json.dump(config, file, indent=4)

    with open(METRICS_FILE, "w") as file:
        json.dump(metrics, file, indent=4)

    log("EXPERIMENT B ISOLATION FOREST FINAL TEST COMPLETED.")
    log(json.dumps(metrics, indent=4))
    log(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
