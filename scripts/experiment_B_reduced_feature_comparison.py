
import json
import gc
import time
from pathlib import Path

import joblib
import hnswlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDOneClassSVM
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
# CONFIGURATION
# ============================================================

ROOT = Path(".")
DATA = ROOT / "dataset/experiment_B/processed"

RESULTS = (
    ROOT / "results/experiment_B/"
    "reduced_feature_comparison_v2"
)

RANKING_DIR = (
    ROOT / "results/experiment_B/"
    "permutation_shap_convergence_v2"
)

OCSVM_RANKING = RANKING_DIR / "ocsvm_permutation_10_ranking.csv"
LOF_RANKING = RANKING_DIR / "lof_permutation_10_ranking.csv"

TRAIN_FILE = DATA / "train.parquet"
VALIDATION_FILE = DATA / "validation.parquet"
TEST_FILE = DATA / "test.parquet"

FEATURE_COUNTS = [5, 10, 15, 20]

K = 20
HNSW_M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 100
THREADS = 2

BATCH_SIZE = 20000

RFF_COMPONENTS = 1024
NU = 0.01
TARGET_VALIDATION_FPR = 0.01
RANDOM_STATE = 42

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

RESULTS.mkdir(parents=True, exist_ok=True)

VALIDATION_ROWS = pq.ParquetFile(
    VALIDATION_FILE
).metadata.num_rows

TEST_ROWS = pq.ParquetFile(
    TEST_FILE
).metadata.num_rows

CURRENT_FEATURES = None


# ============================================================
# GENERAL UTILITIES
# ============================================================

def progress(message):
    print(message, flush=True)


def load_feature_rankings():

    ocsvm = pd.read_csv(OCSVM_RANKING)
    lof = pd.read_csv(LOF_RANKING)

    ocsvm = ocsvm[["Feature", "Rank"]].rename(
        columns={"Rank": "OCSVM_Rank"}
    )

    lof = lof[["Feature", "Rank"]].rename(
        columns={"Rank": "LOF_Rank"}
    )

    merged = pd.merge(
        ocsvm,
        lof,
        on="Feature",
        how="inner"
    )

    if len(merged) != 39:
        raise ValueError(
            "Expected 39 matching features in both rankings."
        )

    merged["Average_Rank"] = (
        merged["OCSVM_Rank"] + merged["LOF_Rank"]
    ) / 2

    merged = merged.sort_values(
        ["Average_Rank", "OCSVM_Rank", "LOF_Rank"]
    ).reset_index(drop=True)

    merged["Combined_Rank"] = np.arange(
        1, len(merged) + 1
    )

    merged.to_csv(
        RESULTS / "combined_feature_ranking.csv",
        index=False
    )

    progress("\nCOMBINED FEATURE RANKING")
    print(merged.to_string(index=False))

    return merged["Feature"].tolist()


def load_training_data(features):

    progress("\nLoading complete benign training dataset...")

    table = pq.read_table(
        TRAIN_FILE,
        columns=features
    )

    X = table.to_pandas().to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite training values detected."
        )

    progress(
        f"Training records loaded: {len(X):,}"
    )

    return X


def iterate_parquet(path, features):

    parquet = pq.ParquetFile(path)

    columns = features + ["Label"]

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns
    ):

        frame = batch.to_pandas()

        X = frame[features].to_numpy(
            dtype=np.float32
        )

        y = frame["Label"].to_numpy(
            dtype=np.uint8
        )

        if not np.isfinite(X).all():
            raise ValueError(
                "Non-finite evaluation values detected."
            )

        yield X, y


# ============================================================
# HNSW TRAINING NEIGHBOUR HELPER
# ============================================================


def get_training_neighbours(index, X_batch, row_ids):

    row_ids = np.asarray(row_ids, dtype=np.int64)

    # Retrieve extra neighbours to handle duplicate vectors
    # and cases where HNSW does not return the query itself.
    search_k = min(K + 32, index.get_current_count())

    while True:

        distances, neighbours = index.knn_query(
            X_batch,
            k=search_k,
            num_threads=THREADS
        )

        neighbours = np.asarray(
            neighbours, dtype=np.int64
        )

        distances = np.asarray(
            distances, dtype=np.float32
        )

        selected_neighbours = np.empty(
            (len(X_batch), K), dtype=np.int64
        )

        selected_distances = np.empty(
            (len(X_batch), K), dtype=np.float32
        )

        insufficient = []

        for i in range(len(X_batch)):

            valid = (
                (neighbours[i] >= 0)
                & (neighbours[i] != row_ids[i])
                & np.isfinite(distances[i])
            )

            valid_positions = np.flatnonzero(valid)

            if len(valid_positions) < K:
                insufficient.append(i)
                continue

            chosen = valid_positions[:K]

            selected_neighbours[i] = neighbours[i, chosen]

            selected_distances[i] = np.sqrt(
                np.maximum(distances[i, chosen], 0)
            )

        if not insufficient:
            return selected_neighbours, selected_distances

        if search_k >= index.get_current_count():
            raise RuntimeError(
                "Unable to retrieve 20 valid neighbours "
                "for some training records."
            )

        search_k = min(
            search_k * 2,
            index.get_current_count()
        )

        progress(
            f"Expanding HNSW neighbour search to {search_k}"
        )



# ============================================================
# APPROXIMATE LOF
# ============================================================

def build_lof_model(X_train, output_dir):

    progress("\nBuilding HNSW index...")

    index = hnswlib.Index(
        space="l2",
        dim=X_train.shape[1]
    )

    index.init_index(
        max_elements=len(X_train),
        ef_construction=EF_CONSTRUCTION,
        M=HNSW_M,
        random_seed=RANDOM_STATE
    )

    index.set_num_threads(THREADS)

    for start in range(
        0, len(X_train), BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(X_train)
        )

        row_ids = np.arange(
            start, end, dtype=np.int64
        )

        index.add_items(
            X_train[start:end],
            row_ids
        )

        progress(
            f"HNSW insertion: {end:,}/{len(X_train):,}"
        )

    index.set_ef(EF_SEARCH)

    # --------------------------------------------------------
    # PASS 1: Calculate every training K-distance.
    # --------------------------------------------------------

    progress(
        "\nPASS 1: Calculating all training K-distances..."
    )

    training_k_distance = np.empty(
        len(X_train),
        dtype=np.float32
    )

    for start in range(
        0, len(X_train), BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(X_train)
        )

        row_ids = np.arange(
            start, end, dtype=np.int64
        )

        _, distances = get_training_neighbours(
            index,
            X_train[start:end],
            row_ids
        )

        training_k_distance[start:end] = (
            distances[:, -1]
        )

        progress(
            f"K-distance: {end:,}/{len(X_train):,}"
        )

    # --------------------------------------------------------
    # PASS 2: Calculate training local reachability density.
    # All K-distances are now available.
    # --------------------------------------------------------

    progress(
        "\nPASS 2: Calculating training local densities..."
    )

    training_lrd = np.empty(
        len(X_train),
        dtype=np.float32
    )

    for start in range(
        0, len(X_train), BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(X_train)
        )

        row_ids = np.arange(
            start, end, dtype=np.int64
        )

        neighbours, distances = get_training_neighbours(
            index,
            X_train[start:end],
            row_ids
        )

        neighbour_kdist = training_k_distance[
            neighbours
        ]

        reachability = np.maximum(
            distances,
            neighbour_kdist
        )

        mean_reachability = np.maximum(
            reachability.mean(axis=1),
            1e-12
        )

        training_lrd[start:end] = (
            1.0 / mean_reachability
        )

        progress(
            f"Local density: {end:,}/{len(X_train):,}"
        )

    # Save the new model artifacts.
    index.save_index(
        str(output_dir / "lof_hnsw_index.bin")
    )

    np.save(
        output_dir / "training_k_distance.npy",
        training_k_distance
    )

    np.save(
        output_dir / "training_lrd.npy",
        training_lrd
    )

    return (
        index,
        training_k_distance,
        training_lrd
    )


def lof_scores(
    index,
    X,
    training_k_distance,
    training_lrd
):

    distances, neighbours = index.knn_query(
        X,
        k=K,
        num_threads=THREADS
    )

    neighbours = np.asarray(
        neighbours,
        dtype=np.int64
    )

    distances = np.sqrt(
        np.maximum(
            np.asarray(distances, dtype=np.float32),
            0
        )
    )

    neighbour_kdist = training_k_distance[
        neighbours
    ]

    reachability = np.maximum(
        distances,
        neighbour_kdist
    )

    query_lrd = 1.0 / np.maximum(
        reachability.mean(axis=1),
        1e-12
    )

    scores = (
        training_lrd[neighbours].mean(axis=1)
        / query_lrd
    )

    return scores.astype(np.float32)


# ============================================================
# APPROXIMATE OCSVM
# ============================================================

def train_ocsvm(X_train, output_dir):

    progress(
        "\nTraining RFF-based Approximate OCSVM..."
    )

    gamma = 1.0 / X_train.shape[1]

    rff = RBFSampler(
        gamma=gamma,
        n_components=RFF_COMPONENTS,
        random_state=RANDOM_STATE
    )

    rff.fit(X_train[:1])

    model = SGDOneClassSVM(
        nu=NU,
        random_state=RANDOM_STATE,
        shuffle=False,
        max_iter=1000,
        tol=1e-3
    )

    for start in range(
        0, len(X_train), BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(X_train)
        )

        transformed = rff.transform(
            X_train[start:end]
        )

        model.partial_fit(transformed)

        progress(
            f"OCSVM training: {end:,}/{len(X_train):,}"
        )

        del transformed

    package = {
        "rff": rff,
        "model": model,
        "gamma": gamma,
        "nu": NU,
        "rff_components": RFF_COMPONENTS,
        "features": X_train.shape[1]
    }

    joblib.dump(
        package,
        output_dir / "approximate_ocsvm_model.joblib"
    )

    return rff, model


def ocsvm_scores(rff, model, X):

    transformed = rff.transform(X)

    scores = -model.decision_function(
        transformed
    )

    del transformed

    return scores.astype(np.float32)


# ============================================================
# VALIDATION THRESHOLD
# ============================================================

def calculate_validation_threshold(score_function):

    progress(
        "\nScoring complete validation dataset..."
    )

    benign_scores = []
    processed = 0
    benign_count = 0

    for X, y in iterate_parquet(
        VALIDATION_FILE,
        CURRENT_FEATURES
    ):

        scores = score_function(X)

        mask = y == 0

        if mask.any():
            benign_scores.append(
                scores[mask]
            )

        benign_count += int(mask.sum())
        processed += len(X)

        progress(
            f"Validation: {processed:,}/{VALIDATION_ROWS:,}"
        )

        del X, y, scores

    all_benign_scores = np.concatenate(
        benign_scores
    )

    threshold = float(
        np.quantile(
            all_benign_scores,
            1.0 - TARGET_VALIDATION_FPR
        )
    )

    validation_fpr = float(
        np.mean(
            all_benign_scores > threshold
        )
    )

    progress(
        f"Validation benign records: {benign_count:,}"
    )

    progress(
        f"Threshold: {threshold:.12f}"
    )

    progress(
        f"Validation FPR: {validation_fpr:.6%}"
    )

    return threshold, validation_fpr


# ============================================================
# COMPLETE TEST EVALUATION
# ============================================================

def evaluate_test(
    score_function,
    threshold,
    output_dir,
    model_name,
    feature_count
):

    progress(
        "\nScoring complete test dataset..."
    )

    scores = np.lib.format.open_memmap(
        output_dir / "test_scores.npy",
        mode="w+",
        dtype=np.float32,
        shape=(TEST_ROWS,)
    )

    labels = np.lib.format.open_memmap(
        output_dir / "test_labels.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(TEST_ROWS,)
    )

    position = 0

    for X, y in iterate_parquet(
        TEST_FILE,
        CURRENT_FEATURES
    ):

        batch_scores = score_function(X)

        count = len(X)

        scores[position:position + count] = (
            batch_scores
        )

        labels[position:position + count] = y

        position += count

        progress(
            f"Test: {position:,}/{TEST_ROWS:,}"
        )

        del X, y, batch_scores

    scores.flush()
    labels.flush()

    if position != TEST_ROWS:
        raise ValueError(
            "Test record count mismatch."
        )

    predictions = np.asarray(
        scores > threshold,
        dtype=np.uint8
    )

    y_true = np.asarray(labels)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "Model": model_name,
        "Feature_Count": feature_count,
        "Features": CURRENT_FEATURES,
        "Threshold": float(threshold),
        "Test_Records": int(TEST_ROWS),
        "Benign_Records": int(
            np.sum(y_true == 0)
        ),
        "Attack_Records": int(
            np.sum(y_true == 1)
        ),
        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "F1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "FPR": float(
            fp / (fp + tn)
        ) if (fp + tn) else 0.0,
        "ROC_AUC": float(
            roc_auc_score(y_true, scores)
        ),
        "PR_AUC": float(
            average_precision_score(y_true, scores)
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    with open(
        output_dir / "test_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame([
        {k: v for k, v in metrics.items()
         if k != "Features"}
    ]).to_csv(
        output_dir / "test_metrics.csv",
        index=False
    )

    del scores
    del labels
    del predictions
    del y_true

    gc.collect()

    progress("\nTEST RESULTS")
    print(
        json.dumps(metrics, indent=4),
        flush=True
    )

    return metrics


# ============================================================
# RUN ONE MODEL AND FEATURE SET
# ============================================================

def run_experiment(
    model_name,
    feature_count,
    selected_features
):

    global CURRENT_FEATURES

    CURRENT_FEATURES = selected_features

    output_dir = (
        RESULTS
        / model_name
        / f"features_{feature_count}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    progress("\n" + "=" * 70)
    progress(f"MODEL: {model_name}")
    progress(f"FEATURE COUNT: {feature_count}")
    progress("=" * 70)

    start_time = time.perf_counter()

    X_train = load_training_data(
        selected_features
    )

    if model_name == "Approximate_LOF":

        index, training_kdist, training_lrd = (
            build_lof_model(
                X_train,
                output_dir
            )
        )

        def score_function(X):
            return lof_scores(
                index,
                X,
                training_kdist,
                training_lrd
            )

    elif model_name == "Approximate_OCSVM":

        rff, model = train_ocsvm(
            X_train,
            output_dir
        )

        def score_function(X):
            return ocsvm_scores(
                rff,
                model,
                X
            )

    else:
        raise ValueError(
            "Unknown model."
        )

    del X_train
    gc.collect()

    threshold, validation_fpr = (
        calculate_validation_threshold(
            score_function
        )
    )

    metrics = evaluate_test(
        score_function,
        threshold,
        output_dir,
        model_name,
        feature_count
    )

    metrics["Validation_FPR"] = (
        validation_fpr
    )

    metrics["Elapsed_Seconds"] = (
        time.perf_counter() - start_time
    )

    with open(
        output_dir / "experiment_summary.json",
        "w"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    del score_function

    if model_name == "Approximate_LOF":
        del index
        del training_kdist
        del training_lrd
    else:
        del rff
        del model

    gc.collect()

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    progress("=" * 70)
    progress(
        "EXPERIMENT B: REDUCED FEATURE COMPARISON"
    )
    progress("=" * 70)

    for file in [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
        OCSVM_RANKING,
        LOF_RANKING
    ]:

        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    progress(
        f"Validation records: {VALIDATION_ROWS:,}"
    )

    progress(
        f"Test records: {TEST_ROWS:,}"
    )

    ranking = load_feature_rankings()

    all_results = []

    for feature_count in FEATURE_COUNTS:

        selected_features = ranking[
            :feature_count
        ]

        progress("\n" + "#" * 70)
        progress(
            f"TOP {feature_count} FEATURES"
        )
        progress(
            ", ".join(selected_features)
        )
        progress("#" * 70)

        for model_name in [
            "Approximate_OCSVM",
            "Approximate_LOF"
        ]:

            result = run_experiment(
                model_name,
                feature_count,
                selected_features
            )

            all_results.append(result)

            current = pd.DataFrame(
                all_results
            )

            current.to_csv(
                RESULTS
                / "combined_reduced_model_results.csv",
                index=False
            )

            progress(
                "\nCompleted configurations: "
                f"{len(all_results)}/8"
            )

    final = pd.DataFrame(
        all_results
    )

    final.to_csv(
        RESULTS
        / "combined_reduced_model_results.csv",
        index=False
    )

    display_columns = [
        "Model",
        "Feature_Count",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "ROC_AUC",
        "PR_AUC"
    ]

    progress("\n" + "=" * 70)
    progress(
        "ALL REDUCED-FEATURE EXPERIMENTS COMPLETED"
    )
    progress("=" * 70)

    print(
        final[display_columns].to_string(
            index=False
        ),
        flush=True
    )

    progress(
        f"\nResults saved in: {RESULTS}"
    )


if __name__ == "__main__":
    main()
