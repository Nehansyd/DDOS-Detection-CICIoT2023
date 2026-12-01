
import json
import time
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

VALIDATION_PATH = (
    PROJECT_DIR / "dataset/experiment_B/processed/validation.parquet"
)

TEST_SCORES_PATH = (
    PROJECT_DIR
    / "results/experiment_B/isolation_forest_baseline/"
    / "test_anomaly_scores.parquet"
)

MODEL_PATH = (
    PROJECT_DIR
    / "results/experiment_B/isolation_forest_baseline/"
    / "isolation_forest_model.joblib"
)

# New folder to protect the previous failed run
OUTPUT_DIR = (
    PROJECT_DIR
    / "results/experiment_B/isolation_forest_threshold_analysis_v2"
)

BATCH_SIZE = 20000

TARGET_FPRS = [0.005, 0.01, 0.02, 0.05]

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
# 2. CHECK INPUT FILES
# ============================================================

def check_inputs():

    required = [
        VALIDATION_PATH,
        TEST_SCORES_PATH,
        MODEL_PATH
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "Choose a new output folder before running again."
        )

    OUTPUT_DIR.mkdir(parents=True)

    print("All required files found.")
    print("New output folder created.")


# ============================================================
# 3. SCORE VALIDATION DATA
# ============================================================

def calculate_validation_benign_scores(model):

    print("\nScoring validation dataset...")

    parquet_file = pq.ParquetFile(VALIDATION_PATH)

    required_columns = FEATURES + ["Label"]

    missing = set(required_columns) - set(
        parquet_file.schema.names
    )

    if missing:
        raise ValueError(
            f"Missing validation columns: {missing}"
        )

    benign_score_batches = []

    total_records = 0
    benign_records = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_columns
    ):

        df = batch.to_pandas()

        X = df[FEATURES].to_numpy(dtype=np.float32)
        labels = df["Label"].to_numpy()

        scores = -model.decision_function(X)

        benign_mask = labels == 0

        benign_score_batches.append(
            scores[benign_mask]
        )

        total_records += len(df)
        benign_records += int(benign_mask.sum())

        if total_records % 1000000 < BATCH_SIZE:
            print(
                f"Validation processed: {total_records:,}"
            )

    benign_scores = np.concatenate(benign_score_batches)

    if len(benign_scores) == 0:
        raise ValueError(
            "No benign validation records found."
        )

    print("\nValidation scoring completed.")
    print(f"Validation records: {total_records:,}")
    print(f"Benign validation records: {benign_records:,}")

    return benign_scores, total_records, benign_records


# ============================================================
# 4. CALCULATE VALIDATION THRESHOLDS
# ============================================================

def calculate_thresholds(benign_scores):

    thresholds = {}

    print("\nCalculated thresholds:")

    for target_fpr in TARGET_FPRS:

        threshold = np.quantile(
            benign_scores,
            1.0 - target_fpr
        )

        thresholds[target_fpr] = float(threshold)

        print(
            f"Target FPR: {target_fpr * 100:.1f}% "
            f"| Threshold: {threshold:.12f}"
        )

    return thresholds


# ============================================================
# 5. EVALUATE SAVED TEST SCORES
# ============================================================

def evaluate_test(thresholds):

    print("\nEvaluating saved test anomaly scores...")

    parquet_file = pq.ParquetFile(TEST_SCORES_PATH)

    # IMPORTANT: These names match the actual Parquet schema.
    required_columns = [
        "Anomaly_Score",
        "Label",
        "Attack_Category"
    ]

    missing = set(required_columns) - set(
        parquet_file.schema.names
    )

    if missing:
        raise ValueError(
            f"Missing test score columns: {missing}"
        )

    results = {}

    for target_fpr, threshold in thresholds.items():

        results[target_fpr] = {
            "threshold": threshold,
            "TP": 0,
            "FP": 0,
            "TN": 0,
            "FN": 0,
            "category_counts": defaultdict(
                lambda: {
                    "records": 0,
                    "detected": 0
                }
            )
        }

    total_records = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_columns
    ):

        df = batch.to_pandas()

        # Correct column name
        scores = df["Anomaly_Score"].to_numpy()

        labels = df["Label"].to_numpy()

        categories = (
            df["Attack_Category"].astype(str).to_numpy()
        )

        benign_mask = labels == 0
        attack_mask = labels == 1

        for target_fpr, threshold in thresholds.items():

            predicted = scores >= threshold

            result = results[target_fpr]

            result["TP"] += int(
                np.sum(predicted & attack_mask)
            )

            result["FP"] += int(
                np.sum(predicted & benign_mask)
            )

            result["TN"] += int(
                np.sum(~predicted & benign_mask)
            )

            result["FN"] += int(
                np.sum(~predicted & attack_mask)
            )

            # Category-wise attack detection
            for category in np.unique(categories[attack_mask]):

                mask = (
                    attack_mask &
                    (categories == category)
                )

                result["category_counts"][category][
                    "records"
                ] += int(mask.sum())

                result["category_counts"][category][
                    "detected"
                ] += int(np.sum(predicted[mask]))

        total_records += len(df)

        if total_records % 1000000 < BATCH_SIZE:
            print(
                f"Test records evaluated: {total_records:,}"
            )

    print("\nTest evaluation completed.")
    print(f"Total test records: {total_records:,}")

    return results, total_records


# ============================================================
# 6. GENERATE METRIC REPORTS
# ============================================================

def create_metric_reports(results, total_records):

    summary_rows = []
    category_rows = []

    for target_fpr, result in results.items():

        tp = result["TP"]
        fp = result["FP"]
        tn = result["TN"]
        fn = result["FN"]

        total = tp + fp + tn + fn

        if total != total_records:
            raise ValueError(
                f"Confusion matrix total mismatch at "
                f"{target_fpr}: {total}"
            )

        precision = (
            tp / (tp + fp) if tp + fp else 0
        )

        recall = (
            tp / (tp + fn) if tp + fn else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        accuracy = (
            (tp + tn) / total if total else 0
        )

        fpr = (
            fp / (fp + tn) if fp + tn else 0
        )

        specificity = (
            tn / (tn + fp) if tn + fp else 0
        )

        summary_rows.append({
            "Target_Validation_FPR": target_fpr,
            "Threshold": result["threshold"],
            "Test_Records": total,
            "True_Positive": tp,
            "False_Positive": fp,
            "True_Negative": tn,
            "False_Negative": fn,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "Test_FPR": fpr,
            "Specificity": specificity
        })

        for category, counts in result[
            "category_counts"
        ].items():

            records = counts["records"]
            detected = counts["detected"]

            category_rows.append({
                "Target_Validation_FPR": target_fpr,
                "Attack_Category": category,
                "Attack_Records": records,
                "Detected_Attacks": detected,
                "Missed_Attacks": records - detected,
                "Recall": (
                    detected / records if records else 0
                )
            })

    summary_df = pd.DataFrame(summary_rows)

    category_df = pd.DataFrame(category_rows)

    summary_df.to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    category_df.to_csv(
        OUTPUT_DIR / "category_threshold_comparison.csv",
        index=False
    )

    return summary_df, category_df


# ============================================================
# 7. SAVE CONFIGURATION
# ============================================================

def save_configuration(
    validation_total,
    validation_benign,
    thresholds,
    test_total
):

    config = {
        "Experiment": "Experiment B",
        "Model": "Isolation Forest",
        "Batch_Size": BATCH_SIZE,
        "Validation_Records": validation_total,
        "Validation_Benign_Records": validation_benign,
        "Test_Records": test_total,
        "Threshold_Calibration": (
            "Benign validation anomaly-score quantiles"
        ),
        "Thresholds": {
            str(key): value
            for key, value in thresholds.items()
        },
        "Test_Threshold_Selection": False,
        "Test_Score_Column": "Anomaly_Score"
    }

    with open(
        OUTPUT_DIR / "threshold_analysis_configuration.json",
        "w"
    ) as file:

        json.dump(config, file, indent=4)


# ============================================================
# 8. MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 65)
    print("EXPERIMENT B - THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 65)

    check_inputs()

    print("\nLoading trained Isolation Forest model...")

    model = joblib.load(MODEL_PATH)

    if len(FEATURES) != 39:
        raise ValueError(
            "Expected exactly 39 features."
        )

    benign_scores, validation_total, validation_benign = (
        calculate_validation_benign_scores(model)
    )

    thresholds = calculate_thresholds(benign_scores)

    results, test_total = evaluate_test(thresholds)

    summary_df, category_df = create_metric_reports(
        results,
        test_total
    )

    save_configuration(
        validation_total,
        validation_benign,
        thresholds,
        test_total
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("THRESHOLD SENSITIVITY ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nOVERALL THRESHOLD COMPARISON")

    print(
        summary_df[
            [
                "Target_Validation_FPR",
                "Threshold",
                "Precision",
                "Recall",
                "F1_Score",
                "Test_FPR",
                "Accuracy"
            ]
        ].to_string(index=False)
    )

    print("\nRESULTS SAVED TO:")
    print(OUTPUT_DIR)

    print(
        f"\nTotal elapsed time: {elapsed:.2f} seconds"
    )


if __name__ == "__main__":
    main()
