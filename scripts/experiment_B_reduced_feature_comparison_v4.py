
import gc
import json
import time
from pathlib import Path

import hnswlib
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset/experiment_B/processed"

OLD_RESULTS = (
    ROOT / "results/experiment_B/reduced_feature_comparison_v2"
)

RESULTS = ROOT / "results/experiment_B/reduced_feature_comparison_v4"

RANKING_DIR = (
    ROOT / "results/experiment_B/permutation_shap_convergence_v2"
)

TRAIN_FILE = DATA / "train.parquet"
VALIDATION_FILE = DATA / "validation.parquet"
TEST_FILE = DATA / "test.parquet"

OC_RANK = RANKING_DIR / "ocsvm_permutation_10_ranking.csv"
LOF_RANK = RANKING_DIR / "lof_permutation_10_ranking.csv"

FEATURE_COUNTS = [5, 10, 15, 20]

K = 20
M = 16
EF_CONSTRUCTION = 200
INITIAL_EF = 100
THREADS = 2
BATCH = 20000

RFF_COMPONENTS = 1024
NU = 0.01
TARGET_FPR = 0.01
SEED = 42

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

TRAIN_ROWS = pq.ParquetFile(TRAIN_FILE).metadata.num_rows
VALIDATION_ROWS = pq.ParquetFile(VALIDATION_FILE).metadata.num_rows
TEST_ROWS = pq.ParquetFile(TEST_FILE).metadata.num_rows

CURRENT_FEATURES = None


def log(message):
    print(message, flush=True)


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


# ============================================================
# FEATURE RANKING
# ============================================================

def combined_ranking():

    a = pd.read_csv(OC_RANK)[["Feature", "Rank"]]
    b = pd.read_csv(LOF_RANK)[["Feature", "Rank"]]

    a = a.rename(columns={"Rank": "OCSVM_Rank"})
    b = b.rename(columns={"Rank": "LOF_Rank"})

    df = a.merge(b, on="Feature", how="inner")

    if len(df) != 39:
        raise ValueError("Expected 39 features in both rankings.")

    df["Average_Rank"] = (
        df["OCSVM_Rank"] + df["LOF_Rank"]
    ) / 2

    df = df.sort_values(
        ["Average_Rank", "OCSVM_Rank", "LOF_Rank"]
    ).reset_index(drop=True)

    df["Combined_Rank"] = np.arange(1, 40)

    df.to_csv(RESULTS / "combined_feature_ranking.csv", index=False)

    log("\nCombined feature ranking:")
    print(df.to_string(index=False))

    return df["Feature"].tolist()


# ============================================================
# DATA READING
# ============================================================

def load_training(features):

    log("\nLoading all benign training records...")

    table = pq.read_table(TRAIN_FILE, columns=features + ["Label"])
    frame = table.to_pandas()
    labels = frame["Label"].to_numpy()
    if not np.all(labels == 0):
        raise ValueError("Experiment B training split must contain only benign records.")
    X = frame[features].to_numpy(dtype=np.float32)

    if len(X) != TRAIN_ROWS:
        raise ValueError("Training record count mismatch.")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite training values found.")

    log(f"Training records: {len(X):,}")
    return X


def batches(path, features):

    parquet = pq.ParquetFile(path)

    for batch in parquet.iter_batches(
        batch_size=BATCH,
        columns=features + ["Label"]
    ):
        df = batch.to_pandas()

        X = df[features].to_numpy(dtype=np.float32)
        y = df["Label"].to_numpy(dtype=np.uint8)

        if not np.isfinite(X).all():
            raise ValueError("Non-finite values found.")

        yield X, y


# ============================================================
# CHECKPOINTED HNSW INDEX
# ============================================================

def build_or_resume_index(X, folder):

    index_path = folder / "lof_hnsw_index.bin"
    state_path = folder / "index_state.json"

    if index_path.exists() and state_path.exists():

        state = json.load(open(state_path))

        if (
            state.get("records") == len(X)
            and state.get("dimensions") == X.shape[1]
            and state.get("complete") is True
        ):

            log("\nLoading saved HNSW index...")

            index = hnswlib.Index(
                space="l2",
                dim=X.shape[1]
            )

            index.load_index(
                str(index_path),
                max_elements=len(X)
            )

            index.set_num_threads(THREADS)
            index.set_ef(INITIAL_EF)

            log("Saved HNSW index loaded.")
            return index

    if index_path.exists() and state_path.exists():

        state = json.load(open(state_path))

        if (
            state.get("records") != len(X)
            or state.get("dimensions") != X.shape[1]
        ):
            raise ValueError(
                "Saved HNSW checkpoint does not match this feature set."
            )

        log("\nResuming HNSW insertion...")

        index = hnswlib.Index(
            space="l2",
            dim=X.shape[1]
        )

        index.load_index(
            str(index_path),
            max_elements=len(X)
        )

        start = int(state["inserted"])

    else:

        log("\nCreating new HNSW index...")

        index = hnswlib.Index(
            space="l2",
            dim=X.shape[1]
        )

        index.init_index(
            max_elements=len(X),
            ef_construction=EF_CONSTRUCTION,
            M=M,
            random_seed=SEED
        )

        start = 0

    index.set_num_threads(THREADS)

    for pos in range(start, len(X), BATCH):

        end = min(pos + BATCH, len(X))

        if end <= start:
            continue

        if end > index.get_current_count():

            actual_start = index.get_current_count()

            index.add_items(
                X[actual_start:end],
                np.arange(actual_start, end, dtype=np.int64)
            )

        # Persist index and insertion progress.
        index.save_index(str(index_path))

        save_json(state_path, {
            "records": len(X),
            "dimensions": X.shape[1],
            "inserted": index.get_current_count(),
            "complete": False
        })

        log(
            f"HNSW insertion: "
            f"{index.get_current_count():,}/{len(X):,}"
        )

    index.save_index(str(index_path))

    save_json(state_path, {
        "records": len(X),
        "dimensions": X.shape[1],
        "inserted": len(X),
        "complete": True
    })

    index.set_ef(INITIAL_EF)

    log("HNSW index saved successfully.")

    return index


# ============================================================
# SAFE NEIGHBOUR SEARCH
# ============================================================

def search_neighbours(index, X, row_ids=None):
    """Query only K+1 candidates first; isolate pathological batches on failure.

    hnswlib's contiguous-array error occurs when graph search returns fewer
    than the requested k. Asking for K+32 (or expanding toward the entire
    index) makes that failure more likely and is unnecessary for LOF. Each
    row is still checked for K usable neighbours. A bounded fallback increases
    ef and candidate count once per problematic row, then fails with context.
    """
    total = index.get_current_count()
    if total <= K:
        raise RuntimeError(f"LOF needs more than {K} indexed training rows; found {total}.")

    result_ids = np.empty((len(X), K), dtype=np.int64)
    result_distances = np.empty((len(X), K), dtype=np.float32)
    query_k = min(K + 1, total)
    index.set_ef(max(INITIAL_EF, query_k))

    try:
        neighbours, distances = index.knn_query(X, k=query_k, num_threads=THREADS)
    except RuntimeError as exc:
        if "contiguous 2D array" not in str(exc):
            raise
        # A smaller query block avoids an all-or-nothing failure on one row.
        neighbours = np.empty((len(X), query_k), dtype=np.int64)
        distances = np.empty((len(X), query_k), dtype=np.float32)
        for i in range(len(X)):
            try:
                index.set_ef(max(256, 8 * query_k))
                neighbours[i:i+1], distances[i:i+1] = index.knn_query(
                    X[i:i+1], k=query_k, num_threads=1
                )
            except RuntimeError as row_exc:
                if "contiguous 2D array" not in str(row_exc):
                    raise
                neighbours[i:i+1], distances[i:i+1] = index.knn_query(
                    X[i:i+1], k=min(K, total), num_threads=1
                )

    for i in range(len(X)):
        valid = (neighbours[i] >= 0) & np.isfinite(distances[i])
        if row_ids is not None:
            valid &= neighbours[i] != row_ids[i]
        chosen = np.flatnonzero(valid)[:K]
        if len(chosen) < K:
            raise RuntimeError(
                f"HNSW returned {len(chosen)} usable neighbours for query row "
                f"{int(row_ids[i]) if row_ids is not None else i}; required {K}. "
                "Stopped after bounded fallback; no unbounded retries were made."
            )
        result_ids[i] = neighbours[i, chosen]
        result_distances[i] = np.sqrt(np.maximum(distances[i, chosen], 0))
    return result_ids, result_distances


# ============================================================
# CHECKPOINTED LOF DENSITIES
# ============================================================

def calculate_lof_densities(index, X, folder):

    kd_path = folder / "training_k_distance.npy"
    kd_state_path = folder / "k_distance_state.json"

    lrd_path = folder / "training_lrd.npy"
    lrd_state_path = folder / "lrd_state.json"

    # --------------------------------------------------------
    # PASS 1: K-distances
    # --------------------------------------------------------

    if (
        kd_path.exists()
        and kd_state_path.exists()
        and json.load(open(kd_state_path)).get("complete")
    ):

        log("\nLoading completed K-distance checkpoint...")
        kdist = np.load(kd_path, mmap_mode="r+")

    else:

        log("\nPASS 1: Calculating training K-distances...")

        resume = kd_path.exists() and kd_state_path.exists()
        kdist = np.lib.format.open_memmap(
            kd_path, mode="r+" if resume else "w+",
            dtype=np.float32, shape=(len(X),)
        )

        start = 0

        if kd_state_path.exists():
            start = int(
                json.load(open(kd_state_path)).get("next_row", 0)
            )

        for pos in range(start, len(X), BATCH):

            end = min(pos + BATCH, len(X))

            ids = np.arange(pos, end, dtype=np.int64)

            _, distances = search_neighbours(
                index,
                X[pos:end],
                ids
            )

            kdist[pos:end] = distances[:, -1]
            kdist.flush()

            save_json(kd_state_path, {
                "next_row": end,
                "complete": end == len(X)
            })

            log(f"K-distance: {end:,}/{len(X):,}")

        save_json(kd_state_path, {
            "next_row": len(X),
            "complete": True
        })

    # --------------------------------------------------------
    # PASS 2: Local reachability densities
    # --------------------------------------------------------

    if (
        lrd_path.exists()
        and lrd_state_path.exists()
        and json.load(open(lrd_state_path)).get("complete")
    ):

        log("\nLoading completed LRD checkpoint...")
        lrd = np.load(lrd_path, mmap_mode="r+")

    else:

        log("\nPASS 2: Calculating local reachability densities...")

        resume = lrd_path.exists() and lrd_state_path.exists()
        lrd = np.lib.format.open_memmap(
            lrd_path, mode="r+" if resume else "w+",
            dtype=np.float32, shape=(len(X),)
        )

        start = 0

        if lrd_state_path.exists():
            start = int(
                json.load(open(lrd_state_path)).get("next_row", 0)
            )

        for pos in range(start, len(X), BATCH):

            end = min(pos + BATCH, len(X))

            ids = np.arange(pos, end, dtype=np.int64)

            neighbours, distances = search_neighbours(
                index,
                X[pos:end],
                ids
            )

            neighbour_kdist = np.asarray(
                kdist[neighbours],
                dtype=np.float32
            )

            reachability = np.maximum(
                distances,
                neighbour_kdist
            )

            mean_reachability = np.maximum(
                reachability.mean(axis=1),
                1e-12
            )

            lrd[pos:end] = 1.0 / mean_reachability
            lrd.flush()

            save_json(lrd_state_path, {
                "next_row": end,
                "complete": end == len(X)
            })

            log(f"Local density: {end:,}/{len(X):,}")

        save_json(lrd_state_path, {
            "next_row": len(X),
            "complete": True
        })

    return kdist, lrd


def lof_scores(index, X, kdist, lrd):

    neighbours, distances = search_neighbours(
        index, X
    )

    neighbour_kdist = np.asarray(
        kdist[neighbours],
        dtype=np.float32
    )

    reachability = np.maximum(
        distances,
        neighbour_kdist
    )

    query_lrd = 1.0 / np.maximum(
        reachability.mean(axis=1),
        1e-12
    )

    return (
        np.asarray(lrd[neighbours]).mean(axis=1)
        / query_lrd
    ).astype(np.float32)


# ============================================================
# APPROXIMATE OCSVM
# ============================================================

def train_ocsvm(X, folder):

    gamma = 1.0 / X.shape[1]

    rff = RBFSampler(
        gamma=gamma,
        n_components=RFF_COMPONENTS,
        random_state=SEED
    )

    rff.fit(X[:1])

    model = SGDOneClassSVM(
        nu=NU,
        random_state=SEED,
        shuffle=False,
        max_iter=1000,
        tol=1e-3
    )

    for pos in range(0, len(X), BATCH):

        end = min(pos + BATCH, len(X))

        transformed = rff.transform(X[pos:end])

        model.partial_fit(transformed)

        log(f"OCSVM training: {end:,}/{len(X):,}")

        del transformed

    joblib.dump(
        {
            "rff": rff,
            "model": model,
            "gamma": gamma,
            "nu": NU,
            "features": X.shape[1],
            "rff_components": RFF_COMPONENTS
        },
        folder / "approximate_ocsvm_model.joblib"
    )

    return rff, model


def ocsvm_scores(rff, model, X):

    transformed = rff.transform(X)

    scores = -model.decision_function(transformed)

    del transformed

    return scores.astype(np.float32)


# ============================================================
# VALIDATION THRESHOLD
# ============================================================

def validation_threshold(score_function, features):

    log("\nScoring complete validation dataset...")

    benign_scores = []
    processed = 0

    for X, y in batches(VALIDATION_FILE, features):

        scores = score_function(X)

        mask = y == 0

        if mask.any():
            benign_scores.append(scores[mask])

        processed += len(X)

        log(
            f"Validation: {processed:,}/{VALIDATION_ROWS:,}"
        )

        del X, y, scores

    all_benign = np.concatenate(benign_scores)

    threshold = float(
        np.quantile(all_benign, 1 - TARGET_FPR)
    )

    actual_fpr = float(
        np.mean(all_benign > threshold)
    )

    log(f"Threshold: {threshold:.12f}")
    log(f"Validation FPR: {actual_fpr:.6%}")

    return threshold, actual_fpr


# ============================================================
# TEST EVALUATION
# ============================================================

def test_model(score_function, threshold, folder, name, count, features):

    log("\nScoring complete test dataset...")

    score_file = folder / "test_scores.npy"
    label_file = folder / "test_labels.npy"
    state_file = folder / "test_scoring_state.json"

    resume = score_file.exists() and label_file.exists() and state_file.exists()

    scores = np.lib.format.open_memmap(
        score_file,
        mode="r+" if resume else "w+",
        dtype=np.float32,
        shape=(TEST_ROWS,)
    )

    labels = np.lib.format.open_memmap(
        label_file,
        mode="r+" if resume else "w+",
        dtype=np.uint8,
        shape=(TEST_ROWS,)
    )

    committed = int(json.load(open(state_file)).get("next_row", 0)) if resume else 0
    if committed < 0 or committed > TEST_ROWS:
        raise ValueError("Invalid test scoring checkpoint; refusing to overwrite it.")
    position = 0
    if committed:
        log(f"Resuming test scoring at row {committed:,}.")

    for X, y in batches(TEST_FILE, features):
        batch_end = position + len(X)
        if batch_end <= committed:
            position = batch_end
            del X, y
            continue
        if position != committed:
            raise ValueError("Test checkpoint does not align with parquet batch boundaries.")

        batch_scores = score_function(X)

        n = len(X)

        scores[position:position+n] = batch_scores
        labels[position:position+n] = y

        position = batch_end

        log(f"Test: {position:,}/{TEST_ROWS:,}")

        save_json(state_file, {"next_row": position, "complete": position == TEST_ROWS})
        committed = position

        del X, y, batch_scores

    scores.flush()
    labels.flush()

    if position != TEST_ROWS:
        raise ValueError("Test count mismatch.")

    y_true = np.asarray(labels)
    y_scores = np.asarray(scores)

    predictions = (y_scores > threshold).astype(np.uint8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "Model": name,
        "Feature_Count": count,
        "Features": features,
        "Threshold": threshold,
        "Test_Records": int(TEST_ROWS),
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "FPR": float(fp / (fp + tn)),
        "ROC_AUC": float(roc_auc_score(y_true, y_scores)),
        "PR_AUC": float(average_precision_score(y_true, y_scores)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    save_json(folder / "test_metrics.json", result)

    pd.DataFrame([
        {k: v for k, v in result.items() if k != "Features"}
    ]).to_csv(folder / "test_metrics.csv", index=False)

    del scores, labels, y_true, y_scores, predictions
    gc.collect()

    log("\nTEST RESULTS")
    print(json.dumps(result, indent=4), flush=True)

    return result


# ============================================================
# RUN CONFIGURATION
# ============================================================

def run_one(name, count, features):

    folder = RESULTS / name / f"features_{count}"
    folder.mkdir(parents=True, exist_ok=True)

    result_file = folder / "test_metrics.json"

    if result_file.exists():
        old = json.load(open(result_file))

        if old.get("Test_Records") == TEST_ROWS:
            log(f"\nAlready completed: {name}, {count} features")
            return old

    start_time = time.perf_counter()

    X = load_training(features)

    if name == "Approximate_LOF":

        index = build_or_resume_index(X, folder)

        kdist, lrd = calculate_lof_densities(
            index, X, folder
        )

        def score_function(data):
            return lof_scores(index, data, kdist, lrd)

    else:

        rff, model = train_ocsvm(X, folder)

        def score_function(data):
            return ocsvm_scores(rff, model, data)

    del X
    gc.collect()

    threshold, val_fpr = validation_threshold(
        score_function, features
    )

    result = test_model(
        score_function,
        threshold,
        folder,
        name,
        count,
        features
    )

    result["Validation_FPR"] = val_fpr
    result["Elapsed_Seconds"] = (
        time.perf_counter() - start_time
    )

    save_json(folder / "experiment_summary.json", result)

    del score_function
    gc.collect()

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    log("=" * 70)
    log("EXPERIMENT B - CHECKPOINTED REDUCED FEATURE COMPARISON")
    log("=" * 70)

    ranking = combined_ranking()

    all_results = []

    # Preserve completed OCSVM 5-feature result from v2.
    previous = (
        OLD_RESULTS
        / "Approximate_OCSVM"
        / "features_5"
        / "test_metrics.json"
    )

    if previous.exists():

        old_result = json.load(open(previous))

        if old_result.get("Test_Records") == TEST_ROWS:

            all_results.append(old_result)

            log(
                "\nPreserved completed OCSVM 5-feature result."
            )

    for count in FEATURE_COUNTS:

        selected = ranking[:count]

        log("\n" + "#" * 70)
        log(f"FEATURE SET: TOP {count}")
        log(", ".join(selected))
        log("#" * 70)

        for name in [
            "Approximate_OCSVM",
            "Approximate_LOF"
        ]:

            # Skip OCSVM-5 if its previous result is valid.
            if (
                name == "Approximate_OCSVM"
                and count == 5
                and previous.exists()
                and json.load(open(previous)).get("Test_Records") == TEST_ROWS
            ):
                continue

            result = run_one(
                name,
                count,
                selected
            )

            all_results.append(result)

            pd.DataFrame(all_results).to_csv(
                RESULTS / "combined_reduced_model_results.csv",
                index=False
            )

            log(
                f"\nCompleted result count: {len(all_results)}/8"
            )

    final = pd.DataFrame(all_results)

    final.to_csv(
        RESULTS / "combined_reduced_model_results.csv",
        index=False
    )

    log("\nALL EXPERIMENTS COMPLETED")

    columns = [
        "Model", "Feature_Count",
        "Accuracy", "Precision", "Recall",
        "F1", "FPR", "ROC_AUC", "PR_AUC"
    ]

    print(final[columns].to_string(index=False))


if __name__ == "__main__":
    main()

