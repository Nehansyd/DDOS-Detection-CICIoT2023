
import json
import time
from pathlib import Path

import joblib
import hnswlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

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

TRAIN_PATH = ROOT / "dataset/experiment_B/processed/train.parquet"
VALIDATION_PATH = ROOT / "dataset/experiment_B/processed/validation.parquet"

OCSVM_PATH = (
    ROOT / "results/experiment_B/ocsvm_nu_tuning/"
    "best_approximate_ocsvm_model.joblib"
)

LOF_INDEX_PATH = (
    ROOT / "results/experiment_B/lof_baseline/lof_hnsw_index.bin"
)

LOF_K_DISTANCE_PATH = (
    ROOT / "results/experiment_B/lof_tuning/best_k_distance.npy"
)

LOF_LRD_PATH = (
    ROOT / "results/experiment_B/lof_tuning/best_training_lrd.npy"
)

OUTPUT_DIR = (
    ROOT / "results/experiment_B/permutation_shap_benchmark_v1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BACKGROUND_SIZE = 20
EXPLAIN_RECORDS = 8
PERMUTATIONS = 2
SEED = 42
K = 20
EF_SEARCH = 100


# ============================================================
# REPRODUCIBILITY
# ============================================================

rng = np.random.default_rng(SEED)

print("=" * 70)
print("EXPERIMENT B - PERMUTATION SHAP BENCHMARK")
print("=" * 70)

print("SHAP version:", shap.__version__)
print("Features:", len(FEATURES))
print("Background records:", BACKGROUND_SIZE)
print("Records per model:", EXPLAIN_RECORDS)
print("Permutations:", PERMUTATIONS)


# ============================================================
# DETERMINISTIC ROW-GROUP SELECTION
# ============================================================

def select_rows(path, count, seed, columns):

    parquet = pq.ParquetFile(path)

    if parquet.metadata.num_rows == 0:
        raise ValueError(f"Empty parquet file: {path}")

    local_rng = np.random.default_rng(seed)

    group_count = parquet.num_row_groups

    selected_groups = local_rng.choice(
        group_count,
        size=count,
        replace=(group_count < count)
    )

    rows = []

    for group_index in selected_groups:

        frame = parquet.read_row_group(
            int(group_index),
            columns=columns
        ).to_pandas()

        if len(frame) == 0:
            continue

        selected_row = int(
            local_rng.integers(0, len(frame))
        )

        rows.append(frame.iloc[selected_row])

    if len(rows) != count:
        raise RuntimeError(
            f"Could only select {len(rows)} of {count} records."
        )

    return pd.DataFrame(rows).reset_index(drop=True)


# ============================================================
# BACKGROUND AND EXPLANATION RECORDS
# ============================================================

print("\nSelecting benign training background...")

background_df = select_rows(
    TRAIN_PATH,
    BACKGROUND_SIZE,
    SEED,
    FEATURES
)

background = background_df[FEATURES].to_numpy(
    dtype=np.float32
)

if not np.isfinite(background).all():
    raise ValueError("Background contains non-finite values.")

print("Background selected:", len(background))

print("\nSelecting validation records...")

validation_df = select_rows(
    VALIDATION_PATH,
    EXPLAIN_RECORDS,
    SEED + 1,
    FEATURES + ["Label", "Attack_Category"]
)

X_explain = validation_df[FEATURES].to_numpy(
    dtype=np.float32
)

if not np.isfinite(X_explain).all():
    raise ValueError("Validation records contain non-finite values.")

validation_df.to_csv(
    OUTPUT_DIR / "benchmark_validation_records.csv",
    index=False
)

print("Validation records selected:", len(X_explain))


# ============================================================
# LOAD OCSVM
# ============================================================

print("\nLoading Approximate OCSVM...")

ocsvm_package = joblib.load(OCSVM_PATH)

rff = ocsvm_package["rff"]
ocsvm_model = ocsvm_package["model"]


def ocsvm_score(X):

    X = np.asarray(X, dtype=np.float32)

    transformed = rff.transform(X)

    # Higher values represent more anomalous records.
    scores = -ocsvm_model.decision_function(transformed)

    return np.asarray(scores).reshape(-1)


print("Approximate OCSVM loaded.")


# ============================================================
# LOAD APPROXIMATE LOF
# ============================================================

print("\nLoading Approximate LOF...")

lof_index = hnswlib.Index(
    space="l2",
    dim=len(FEATURES)
)

lof_index.load_index(str(LOF_INDEX_PATH))
lof_index.set_ef(EF_SEARCH)

training_k_distance = np.load(
    LOF_K_DISTANCE_PATH
).astype(np.float32)

training_lrd = np.load(
    LOF_LRD_PATH
).astype(np.float32)

if len(training_k_distance) != lof_index.get_current_count():
    raise ValueError("LOF k-distance array size mismatch.")

if len(training_lrd) != lof_index.get_current_count():
    raise ValueError("LOF LRD array size mismatch.")


def lof_score(X):

    X = np.ascontiguousarray(
        X,
        dtype=np.float32
    )

    neighbour_ids, squared_distances = lof_index.knn_query(
        X,
        k=K,
        num_threads=2
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0.0)
    )

    neighbour_k = training_k_distance[neighbour_ids]
    neighbour_lrd = training_lrd[neighbour_ids]

    reachability = np.maximum(
        distances,
        neighbour_k
    )

    mean_neighbour_lrd = np.mean(
        neighbour_lrd,
        axis=1
    )

    # Same approximate LOF score formula used in the experiment.
    return (
        mean_neighbour_lrd *
        np.mean(reachability, axis=1)
    )


print("Approximate LOF loaded.")


# ============================================================
# MODEL FUNCTION VALIDATION
# ============================================================

for model_name, score_function in [
    ("OCSVM", ocsvm_score),
    ("LOF", lof_score)
]:

    test_scores = score_function(X_explain)

    if len(test_scores) != len(X_explain):
        raise ValueError(f"{model_name}: invalid output shape.")

    if not np.isfinite(test_scores).all():
        raise ValueError(f"{model_name}: non-finite scores.")

    print(
        f"{model_name} scoring function verified:",
        len(test_scores),
        "records"
    )


# ============================================================
# PERMUTATION SHAP BENCHMARK
# ============================================================

max_evals = (
    2 * len(FEATURES) * PERMUTATIONS + 1
)

print("\nMaximum evaluations per record:", max_evals)

benchmark_results = []

model_functions = [
    ("Approximate OCSVM", ocsvm_score),
    ("HNSW Approximate LOF", lof_score)
]


for model_name, score_function in model_functions:

    print("\n" + "=" * 70)
    print("EXPLAINING:", model_name)
    print("=" * 70)

    masker = shap.maskers.Independent(
        background,
        max_samples=BACKGROUND_SIZE
    )

    explainer = shap.PermutationExplainer(
        score_function,
        masker,
        feature_names=FEATURES,
        seed=SEED
    )

    contribution_rows = []

    total_start = time.perf_counter()

    max_additivity_error = 0.0

    for record_index in range(EXPLAIN_RECORDS):

        row = X_explain[record_index:record_index + 1]

        record_start = time.perf_counter()

        explanation = explainer(
            row,
            max_evals=max_evals,
            silent=True
        )

        elapsed = time.perf_counter() - record_start

        shap_values = np.asarray(
            explanation.values
        ).reshape(-1)

        base_value = float(
            np.asarray(explanation.base_values).reshape(-1)[0]
        )

        actual_score = float(
            score_function(row)[0]
        )

        reconstructed_score = (
            base_value + np.sum(shap_values)
        )

        additivity_error = abs(
            actual_score - reconstructed_score
        )

        relative_error = (
            additivity_error /
            max(abs(actual_score), 1e-12)
        )

        max_additivity_error = max(
            max_additivity_error,
            relative_error
        )

        contribution_rows.append({
            "Record_Index": record_index,
            "Label": int(validation_df.iloc[record_index]["Label"]),
            "Attack_Category": str(
                validation_df.iloc[record_index]["Attack_Category"]
            ),
            "Base_Value": base_value,
            "Model_Score": actual_score,
            "Reconstructed_Score": reconstructed_score,
            "Absolute_Additivity_Error": additivity_error,
            "Relative_Additivity_Error": relative_error,
            "Explanation_Time_Seconds": elapsed
        })

        for feature_index, feature in enumerate(FEATURES):
            contribution_rows[-1][feature] = float(
                shap_values[feature_index]
            )

        print(
            f"{model_name}: record "
            f"{record_index + 1}/{EXPLAIN_RECORDS} "
            f"| {elapsed:.2f} seconds "
            f"| relative additivity error: {relative_error:.3e}"
        )

    total_elapsed = time.perf_counter() - total_start

    contribution_df = pd.DataFrame(contribution_rows)

    safe_name = (
        "ocsvm" if "OCSVM" in model_name else "lof"
    )

    contribution_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_permutation_shap_values.csv",
        index=False
    )

    shap_matrix = contribution_df[FEATURES].to_numpy(
        dtype=np.float64
    )

    importance = np.mean(
        np.abs(shap_matrix),
        axis=0
    )

    ranking_df = pd.DataFrame({
        "Feature": FEATURES,
        "Mean_Absolute_SHAP": importance
    }).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    ranking_df.insert(
        0,
        "Rank",
        np.arange(1, len(ranking_df) + 1)
    )

    ranking_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_feature_ranking.csv",
        index=False
    )

    mean_time = total_elapsed / EXPLAIN_RECORDS

    estimated_seconds = (
        mean_time * 23001190
    )

    result = {
        "model": model_name,
        "background_records": BACKGROUND_SIZE,
        "explained_records": EXPLAIN_RECORDS,
        "features": len(FEATURES),
        "permutations": PERMUTATIONS,
        "max_evaluations_per_record": max_evals,
        "total_runtime_seconds": total_elapsed,
        "mean_runtime_per_record_seconds": mean_time,
        "rough_full_validation_runtime_seconds": estimated_seconds,
        "rough_full_validation_runtime_days": (
            estimated_seconds / 86400
        ),
        "maximum_relative_additivity_error": (
            max_additivity_error
        ),
        "output_values": (
            f"{safe_name}_permutation_shap_values.csv"
        ),
        "output_ranking": (
            f"{safe_name}_feature_ranking.csv"
        )
    }

    benchmark_results.append(result)

    print("\nTOP 10 FEATURES")
    print(ranking_df.head(10).to_string(index=False))

    print("\nMODEL BENCHMARK")
    print(json.dumps(result, indent=4))


# ============================================================
# FINAL BENCHMARK SUMMARY
# ============================================================

summary = {
    "experiment": "B",
    "method": "SHAP PermutationExplainer",
    "shap_version": shap.__version__,
    "feature_count": len(FEATURES),
    "background_records": BACKGROUND_SIZE,
    "validation_records_explained_per_model": EXPLAIN_RECORDS,
    "permutations": PERMUTATIONS,
    "models": benchmark_results,
    "full_dataset_run_approved": False,
    "note": (
        "Benchmark only. Full validation processing must wait "
        "for runtime, numerical and explanation-stability review."
    )
}

with open(
    OUTPUT_DIR / "permutation_shap_benchmark_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("PERMUTATION SHAP BENCHMARK COMPLETED")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

