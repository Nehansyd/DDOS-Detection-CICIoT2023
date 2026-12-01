
import json
import time
import gc
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# ============================================================
# STAGE 4.1: ISOLATION FOREST
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "processed" / "stage3"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "isolation_forest"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "train.parquet"
VAL_FILE = DATA_DIR / "validation.parquet"
TEST_FILE = DATA_DIR / "test.parquet"

BATCH_SIZE = 100_000
RANDOM_STATE = 42
N_ESTIMATORS = 100
TARGET_VALIDATION_FPR = 0.01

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

METADATA = ["Attack_Category", "Label", "Source_File"]

print("=" * 70)
print("ISOLATION FOREST - TRAINING AND EVALUATION")
print("=" * 70)

start_time = time.time()

for path in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)

# ============================================================
# STEP 1: LOAD BENIGN TRAINING DATA
# ============================================================

print("\nSTEP 1: Loading benign training data...")

train_df = pd.read_parquet(
    TRAIN_FILE,
    columns=FEATURES + ["Label"]
)

if not (train_df["Label"] == 0).all():
    raise ValueError("Training data contains attack records.")

X_train = train_df[FEATURES].to_numpy(
    dtype=np.float32,
    copy=True
)

print(f"Training records: {len(X_train):,}")
print(f"Features: {X_train.shape[1]}")

del train_df
gc.collect()

# ============================================================
# STEP 2: TRAIN ISOLATION FOREST
# ============================================================

print("\nSTEP 2: Training Isolation Forest...")

model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples="auto",
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

training_start = time.time()

model.fit(X_train)

training_seconds = time.time() - training_start

print("Training completed.")
print(f"Training time: {training_seconds:.2f} seconds")

MODEL_PATH = MODEL_DIR / "isolation_forest_model.joblib"

joblib.dump(model, MODEL_PATH)

print(f"Model saved: {MODEL_PATH}")

del X_train
gc.collect()

# ============================================================
# STEP 3: VALIDATION SCORE CALCULATION
# ============================================================

print("\nSTEP 3: Calculating validation anomaly scores...")

val_file = pq.ParquetFile(VAL_FILE)

validation_benign_scores = []
validation_attack_scores = []

validation_rows = 0

for batch in val_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=FEATURES + ["Label"]
):

    df = batch.to_pandas()

    X = df[FEATURES].to_numpy(
        dtype=np.float32,
        copy=True
    )

    # Higher score = more anomalous.
    scores = -model.decision_function(X)

    labels = df["Label"].to_numpy(dtype=np.int8)

    validation_benign_scores.append(scores[labels == 0])
    validation_attack_scores.append(scores[labels == 1])

    validation_rows += len(df)

    print(f"Validation processed: {validation_rows:,}")

    del df, X, scores, labels
    gc.collect()

if not validation_benign_scores or sum(
    len(x) for x in validation_benign_scores
) == 0:
    raise ValueError("No benign validation records found.")

val_benign = np.concatenate(validation_benign_scores)

val_attack = (
    np.concatenate(validation_attack_scores)
    if sum(len(x) for x in validation_attack_scores) > 0
    else np.array([], dtype=np.float32)
)

# ============================================================
# STEP 4: CALIBRATE THRESHOLD USING BENIGN VALIDATION
# ============================================================

print("\nSTEP 4: Calibrating anomaly threshold...")

threshold = float(
    np.quantile(
        val_benign,
        1 - TARGET_VALIDATION_FPR
    )
)

validation_benign_fpr = float(
    np.mean(val_benign > threshold)
)

print(f"Target validation FPR: {TARGET_VALIDATION_FPR:.4f}")
print(f"Selected anomaly threshold: {threshold:.8f}")
print(f"Observed validation benign FPR: {validation_benign_fpr:.6f}")

del validation_benign_scores, validation_attack_scores
del val_benign, val_attack
gc.collect()

# ============================================================
# STEP 5: TEST EVALUATION
# ============================================================

print("\nSTEP 5: Evaluating on untouched test data...")

test_file = pq.ParquetFile(TEST_FILE)

all_test_scores = []
all_test_labels = []

score_output_path = RESULT_DIR / "test_anomaly_scores.parquet"

writer = None
test_rows = 0

try:

    for batch in test_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + METADATA
    ):

        df = batch.to_pandas()

        X = df[FEATURES].to_numpy(
            dtype=np.float32,
            copy=True
        )

        scores = -model.decision_function(X)

        labels = df["Label"].to_numpy(dtype=np.int8)

        predictions = (scores > threshold).astype(np.int8)

        # Save scores and predictions for later analysis.
        output_df = pd.DataFrame({
            "Attack_Category": df["Attack_Category"].astype(str),
            "Label": labels,
            "Source_File": df["Source_File"].astype(str),
            "Anomaly_Score": scores,
            "Predicted_Label": predictions
        })

        table = pa.Table.from_pandas(
            output_df,
            preserve_index=False
        )

        if writer is None:
            writer = pq.ParquetWriter(
                score_output_path,
                table.schema,
                compression="zstd"
            )

        writer.write_table(table)

        all_test_scores.append(scores.astype(np.float32))
        all_test_labels.append(labels)

        test_rows += len(df)

        print(f"Test processed: {test_rows:,}")

        del df, X, scores, labels, predictions
        del output_df, table
        gc.collect()

finally:

    if writer is not None:
        writer.close()

test_scores = np.concatenate(all_test_scores)
y_test = np.concatenate(all_test_labels)

y_pred = (test_scores > threshold).astype(np.int8)

# ============================================================
# STEP 6: CALCULATE PERFORMANCE METRICS
# ============================================================

print("\nSTEP 6: Calculating performance metrics...")

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

fpr = fp / (fp + tn) if (fp + tn) else 0.0

roc_auc = roc_auc_score(
    y_test,
    test_scores
)

pr_auc = average_precision_score(
    y_test,
    test_scores
)

accuracy = float(np.mean(y_pred == y_test))

metrics = {
    "Model": "Isolation Forest",
    "Training_Records": 605998,
    "Number_of_Features": len(FEATURES),
    "Number_of_Trees": N_ESTIMATORS,
    "Max_Samples": "auto",
    "Threshold": threshold,
    "Target_Validation_Benign_FPR": TARGET_VALIDATION_FPR,
    "Observed_Validation_Benign_FPR": validation_benign_fpr,
    "Test_Records": int(len(y_test)),
    "Test_Benign": int((y_test == 0).sum()),
    "Test_Attack": int((y_test == 1).sum()),
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Recall": float(recall),
    "F1_Score": float(f1),
    "False_Positive_Rate": float(fpr),
    "ROC_AUC": float(roc_auc),
    "PR_AUC": float(pr_auc),
    "Training_Time_Seconds": float(training_seconds),
    "Total_Elapsed_Seconds": float(time.time() - start_time)
}

with open(RESULT_DIR / "isolation_forest_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULT_DIR / "isolation_forest_metrics.csv",
    index=False
)

confusion = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual_Benign", "Actual_Attack"],
    columns=["Predicted_Benign", "Predicted_Attack"]
)

confusion.to_csv(
    RESULT_DIR / "confusion_matrix.csv"
)

# ============================================================
# STEP 7: CATEGORY-WISE PERFORMANCE
# ============================================================

print("\nSTEP 7: Category-wise evaluation...")

category_results = []

score_df = pq.read_table(
    score_output_path,
    columns=["Attack_Category", "Label", "Anomaly_Score", "Predicted_Label"]
).to_pandas()

for category, group in score_df.groupby("Attack_Category"):

    actual = group["Label"].to_numpy(dtype=np.int8)
    predicted = group["Predicted_Label"].to_numpy(dtype=np.int8)

    category_results.append({
        "Attack_Category": category,
        "Records": len(group),
        "Benign_Records": int((actual == 0).sum()),
        "Attack_Records": int((actual == 1).sum()),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1_Score": f1_score(
            actual, predicted, zero_division=0
        )
    })

pd.DataFrame(category_results).to_csv(
    RESULT_DIR / "category_wise_metrics.csv",
    index=False
)

del score_df, test_scores, y_test, y_pred
gc.collect()

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("ISOLATION FOREST COMPLETED")
print("=" * 70)

for key, value in metrics.items():
    print(f"{key}: {value}")

print(f"\nModel saved: {MODEL_PATH}")
print(f"Results saved: {RESULT_DIR}")
print("=" * 70)
