
from pathlib import Path

import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
import joblib
import shap
import hnswlib

from scipy.stats import pearsonr


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

EXPERIMENT_DIR = PROJECT_DIR / "results" / "experiment_B"

PROCESSED_TEST = (
    PROJECT_DIR
    / "dataset/experiment_B/processed/test.parquet"
)

VALIDATION_ROWS = 10000
BATCH_SIZE = 10000

K = 20
EF_SEARCH = 100
THREADS = 2
EPSILON = 1e-12

# Numerical tolerance for score reproduction.
ABS_TOLERANCE = 1e-5
REL_TOLERANCE = 1e-5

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
# 2. PATHS
# ============================================================

LOF_INDEX_PATH = (
    EXPERIMENT_DIR
    / "lof_baseline/lof_hnsw_index.bin"
)

LOF_K_DISTANCE_PATH = (
    EXPERIMENT_DIR
    / "lof_tuning/best_k_distance.npy"
)

LOF_TRAINING_LRD_PATH = (
    EXPERIMENT_DIR
    / "lof_tuning/best_training_lrd.npy"
)

LOF_SAVED_SCORES_PATH = (
    EXPERIMENT_DIR
    / "lof_final_test/test_lof_scores.parquet"
)

OCSVM_MODEL_PATH = (
    EXPERIMENT_DIR
    / "ocsvm_nu_tuning/best_approximate_ocsvm_model.joblib"
)

OCSVM_SAVED_SCORES_PATH = (
    EXPERIMENT_DIR
    / "ocsvm_final_test/test_ocsvm_scores.parquet"
)


# ============================================================
# 3. GENERAL FUNCTIONS
# ============================================================

def header(message):
    print("\n" + "=" * 72)
    print(message)
    print("=" * 72, flush=True)


def require_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def read_first_batch(path, columns, batch_size):

    parquet_file = pq.ParquetFile(path)

    available = parquet_file.schema_arrow.names

    missing = [
        column for column in columns
        if column not in available
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    batches = parquet_file.iter_batches(
        batch_size=batch_size,
        columns=columns,
    )

    try:
        batch = next(iter(batches))
    except StopIteration:
        raise ValueError(f"No records found in {path}")

    return batch.to_pandas()


def identify_score_column(path):

    parquet_file = pq.ParquetFile(path)

    candidates = []

    for field in parquet_file.schema_arrow:

        name = field.name.lower()

        if (
            "score" in name
            and (
                pa.types.is_floating(field.type)
                or pa.types.is_integer(field.type)
            )
        ):
            candidates.append(field.name)

    if not candidates:
        raise ValueError(
            f"No numeric score column found in {path.name}.\n"
            f"Available columns: {parquet_file.schema_arrow.names}"
        )

    preferred_names = [
        "lof_score",
        "anomaly_score",
        "ocsvm_score",
        "score",
    ]

    for preferred in preferred_names:

        for candidate in candidates:

            if candidate.lower() == preferred:
                return candidate

    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        f"Multiple possible score columns in {path.name}: "
        f"{candidates}"
    )


def compare_scores(model_name, calculated, saved):

    calculated = np.asarray(
        calculated,
        dtype=np.float64,
    ).reshape(-1)

    saved = np.asarray(
        saved,
        dtype=np.float64,
    ).reshape(-1)

    if len(calculated) != len(saved):
        raise ValueError(
            f"{model_name}: calculated and saved score "
            "counts do not match."
        )

    if not np.isfinite(calculated).all():
        raise ValueError(
            f"{model_name}: calculated scores contain "
            "non-finite values."
        )

    if not np.isfinite(saved).all():
        raise ValueError(
            f"{model_name}: saved scores contain "
            "non-finite values."
        )

    differences = np.abs(calculated - saved)

    max_difference = float(differences.max())
    mean_difference = float(differences.mean())

    correlation = float(
        pearsonr(calculated, saved).statistic
    )

    passed = np.allclose(
        calculated,
        saved,
        atol=ABS_TOLERANCE,
        rtol=REL_TOLERANCE,
    )

    print(f"\n{model_name} score comparison")
    print("-" * 50)
    print("Records compared:", len(calculated))
    print("Maximum absolute difference:", max_difference)
    print("Mean absolute difference:", mean_difference)
    print("Pearson correlation:", correlation)
    print("Numerical reproduction:", "PASSED" if passed else "FAILED")

    return passed


# ============================================================
# 4. VALIDATE ENVIRONMENT AND FILES
# ============================================================

def main():

    header("LOF AND OCSVM - SHAP SCORING VALIDATION")

    print("Python:", sys.version.split()[0])
    print("SHAP:", shap.__version__)
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)

    paths = [
        PROCESSED_TEST,
        LOF_INDEX_PATH,
        LOF_K_DISTANCE_PATH,
        LOF_TRAINING_LRD_PATH,
        LOF_SAVED_SCORES_PATH,
        OCSVM_MODEL_PATH,
        OCSVM_SAVED_SCORES_PATH,
    ]

    for path in paths:
        require_file(path)

    print("\nAll required files exist.")

    # ========================================================
    # 5. LOAD TEST FEATURES
    # ========================================================

    header("LOADING EXPERIMENT B TEST FEATURES")

    test_df = read_first_batch(
        PROCESSED_TEST,
        FEATURES,
        VALIDATION_ROWS,
    )

    X = test_df[FEATURES].to_numpy(
        dtype=np.float32
    )

    if X.shape != (VALIDATION_ROWS, len(FEATURES)):
        raise ValueError(
            f"Unexpected feature matrix shape: {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Test features contain non-finite values."
        )

    print("Feature matrix shape:", X.shape)
    print("Number of features:", len(FEATURES))
    print("Non-finite values: 0")

    # ========================================================
    # 6. APPROXIMATE LOF SCORING FUNCTION
    # ========================================================

    header("VALIDATING APPROXIMATE LOF")

    print("Loading HNSW index...")

    index = hnswlib.Index(
        space="l2",
        dim=len(FEATURES),
    )

    index.load_index(str(LOF_INDEX_PATH))

    index.set_ef(EF_SEARCH)
    index.set_num_threads(THREADS)

    index_count = index.get_current_count()

    print("HNSW indexed records:", index_count)

    training_k_distance = np.load(
        LOF_K_DISTANCE_PATH
    )

    training_lrd = np.load(
        LOF_TRAINING_LRD_PATH
    )

    print(
        "Training k-distance records:",
        len(training_k_distance),
    )

    print(
        "Training LRD records:",
        len(training_lrd),
    )

    if len(training_k_distance) != index_count:
        raise ValueError(
            "LOF k-distance count does not match HNSW index."
        )

    if len(training_lrd) != index_count:
        raise ValueError(
            "LOF LRD count does not match HNSW index."
        )

    if not np.isfinite(training_k_distance).all():
        raise ValueError("Invalid LOF training k-distance values.")

    if not np.isfinite(training_lrd).all():
        raise ValueError("Invalid LOF training LRD values.")

    print("\nSearching for nearest neighbours...")

    neighbour_ids, squared_distances = index.knn_query(
        X,
        k=K,
        num_threads=THREADS,
    )

    # HNSW L2 returns squared Euclidean distances.
    distances = np.sqrt(
        np.maximum(squared_distances, 0)
    )

    # Reachability distance:
    # max(query-neighbour distance, neighbour training k-distance).
    neighbour_k_distances = training_k_distance[
        neighbour_ids
    ]

    reachability = np.maximum(
        distances,
        neighbour_k_distances,
    )

    # Query local reachability density.
    query_lrd = 1.0 / (
        np.mean(reachability, axis=1) + EPSILON
    )

    # Approximate LOF score.
    neighbour_training_lrd = training_lrd[
        neighbour_ids
    ]

    calculated_lof_scores = (
        np.mean(neighbour_training_lrd, axis=1)
        / query_lrd
    )

    print("Calculated LOF scores:", len(calculated_lof_scores))

    # Read corresponding saved scores.
    lof_score_column = identify_score_column(
        LOF_SAVED_SCORES_PATH
    )

    print("Saved LOF score column:", lof_score_column)

    saved_lof_df = read_first_batch(
        LOF_SAVED_SCORES_PATH,
        [lof_score_column],
        VALIDATION_ROWS,
    )

    saved_lof_scores = saved_lof_df[
        lof_score_column
    ].to_numpy(dtype=np.float64)

    lof_passed = compare_scores(
        "Approximate LOF",
        calculated_lof_scores,
        saved_lof_scores,
    )

    # ========================================================
    # 7. APPROXIMATE OCSVM SCORING FUNCTION
    # ========================================================

    header("VALIDATING APPROXIMATE OCSVM")

    print("Loading saved RFF + SGDOneClassSVM package...")

    package = joblib.load(
        OCSVM_MODEL_PATH
    )

    if not isinstance(package, dict):
        raise TypeError(
            "Expected OCSVM model package to be a dictionary."
        )

    if "rff" not in package or "model" not in package:
        raise ValueError(
            "OCSVM package must contain 'rff' and 'model'."
        )

    rff = package["rff"]
    ocsvm = package["model"]

    print("RFF type:", type(rff).__name__)
    print("OCSVM type:", type(ocsvm).__name__)
    print("RFF input features:", rff.n_features_in_)
    print("RFF output features:", rff.n_components)
    print("OCSVM input features:", ocsvm.n_features_in_)

    if rff.n_features_in_ != len(FEATURES):
        raise ValueError(
            "RFF input dimension does not match the 39 features."
        )

    if ocsvm.n_features_in_ != rff.n_components:
        raise ValueError(
            "OCSVM input dimension does not match RFF output."
        )

    print("\nTransforming original features using RFF...")

    transformed = rff.transform(X)

    if transformed.shape[1] != 1024:
        raise ValueError(
            f"Expected 1024 RFF features, got {transformed.shape[1]}"
        )

    # SGDOneClassSVM decision_function:
    # higher decision values indicate more normal observations.
    decision_values = ocsvm.decision_function(
        transformed
    ).reshape(-1)

    # Reverse the sign so higher scores indicate more anomalous.
    calculated_ocsvm_scores = -decision_values

    print(
        "Calculated OCSVM anomaly scores:",
        len(calculated_ocsvm_scores),
    )

    ocsvm_score_column = identify_score_column(
        OCSVM_SAVED_SCORES_PATH
    )

    print(
        "Saved OCSVM score column:",
        ocsvm_score_column,
    )

    saved_ocsvm_df = read_first_batch(
        OCSVM_SAVED_SCORES_PATH,
        [ocsvm_score_column],
        VALIDATION_ROWS,
    )

    saved_ocsvm_scores = saved_ocsvm_df[
        ocsvm_score_column
    ].to_numpy(dtype=np.float64)

    ocsvm_passed = compare_scores(
        "Approximate OCSVM",
        calculated_ocsvm_scores,
        saved_ocsvm_scores,
    )

    # ========================================================
    # 8. FINAL VALIDATION
    # ========================================================

    header("FINAL SHAP SCORING VALIDATION")

    print(
        "Approximate LOF:",
        "PASSED" if lof_passed else "FAILED",
    )

    print(
        "Approximate OCSVM:",
        "PASSED" if ocsvm_passed else "FAILED",
    )

    if lof_passed and ocsvm_passed:

        print("\nBOTH SCORING FUNCTIONS VALIDATED.")

        print(
            "We can proceed to SHAP explainer development."
        )

    else:

        print("\nVALIDATION FAILED.")

        print(
            "Do not calculate or interpret SHAP values yet."
        )

        print(
            "The scoring functions must reproduce the "
            "original saved scores first."
        )

    header("VALIDATION SCRIPT COMPLETED")

    if not (lof_passed and ocsvm_passed):
        sys.exit(1)


if __name__ == "__main__":
    main()

