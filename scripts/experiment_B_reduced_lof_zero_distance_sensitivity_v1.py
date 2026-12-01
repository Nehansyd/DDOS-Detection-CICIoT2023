#!/usr/bin/env python3
"""Full-record LOF sensitivity audit for reduced feature sets.

Reuses the saved reduced-feature HNSW indexes and all existing trained artifacts.
It recomputes training neighborhood reachability, recalibrates thresholds on the
complete validation split, and evaluates the complete test split under the
production 1e-12 density floor and two data-derived sensitivity floors.

Outputs go to a new versioned folder. Existing experiment outputs are read-only.
The run is checkpointed by parquet batch and can be resumed with --resume.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import hnswlib
import numpy as np
import pandas as pd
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/experiment_B/processed"
RESULTS = ROOT / "results/experiment_B/reduced_lof_zero_distance_sensitivity_v1"
SOURCE_RESULTS = ROOT / "results/experiment_B/reduced_feature_comparison_v4/Approximate_LOF"
RANKING_FILE = ROOT / "results/experiment_B/reduced_feature_comparison_v4/combined_feature_ranking.csv"
TRAIN_FILE = DATA / "train.parquet"
VALIDATION_FILE = DATA / "validation.parquet"
TEST_FILE = DATA / "test.parquet"
FEATURE_COUNTS = [5, 10, 15, 20]
K = 20
EF_SEARCH = 100
THREADS = 2
BATCH = 20000
TARGET_FPR = 0.01
BASELINE_EPSILON = 1e-12
SCENARIOS = ["production_1e-12", "positive_train_p0_1", "positive_train_p1"]

FEATURES_ALL = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number",
    "psh_flag_number", "ack_flag_number", "ece_flag_number",
    "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP",
    "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP",
    "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG",
    "Std", "Tot size", "IAT", "Number", "Variance"
]


def save_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def load_json(path):
    with path.open() as f:
        return json.load(f)


def log(message):
    print(message, flush=True)


def search_neighbours(index, X, row_ids=None):
    """Match the v4 scoring query: K usable neighbors, excluding self for train."""
    total = index.get_current_count()
    if total <= K:
        raise RuntimeError(f"LOF needs more than {K} indexed rows; found {total}.")
    query_k = min(K + 1, total)
    index.set_ef(max(EF_SEARCH, query_k))
    try:
        neighbours, squared = index.knn_query(X, k=query_k, num_threads=THREADS)
    except RuntimeError as exc:
        if "contiguous 2D array" not in str(exc):
            raise
        neighbours = np.empty((len(X), query_k), dtype=np.int64)
        squared = np.empty((len(X), query_k), dtype=np.float32)
        for i in range(len(X)):
            try:
                index.set_ef(max(256, 8 * query_k))
                neighbours[i:i + 1], squared[i:i + 1] = index.knn_query(
                    X[i:i + 1], k=query_k, num_threads=1
                )
            except RuntimeError as row_exc:
                if "contiguous 2D array" not in str(row_exc):
                    raise
                neighbours[i:i + 1], squared[i:i + 1] = index.knn_query(
                    X[i:i + 1], k=min(K, total), num_threads=1
                )
    ids_out = np.empty((len(X), K), dtype=np.int64)
    distances_out = np.empty((len(X), K), dtype=np.float32)
    for i in range(len(X)):
        valid = (neighbours[i] >= 0) & np.isfinite(squared[i])
        if row_ids is not None:
            valid &= neighbours[i] != row_ids[i]
        chosen = np.flatnonzero(valid)[:K]
        if len(chosen) < K:
            raise RuntimeError(f"Only {len(chosen)} neighbors for row {i}.")
        ids_out[i] = neighbours[i, chosen]
        distances_out[i] = np.sqrt(np.maximum(squared[i, chosen], 0))
    return ids_out, distances_out


def score_batch(index, X, kdist, lrd_arrays, epsilons):
    ids, distances = search_neighbours(index, np.ascontiguousarray(X, dtype=np.float32))
    neighbour_kdist = np.asarray(kdist[ids], dtype=np.float32)
    reachability = np.maximum(distances, neighbour_kdist)
    mean_reachability = reachability.mean(axis=1).astype(np.float32)
    scores = np.empty((len(X), len(SCENARIOS)), dtype=np.float32)
    for j, (lrd, epsilon) in enumerate(zip(lrd_arrays, epsilons)):
        query_lrd = 1.0 / np.maximum(mean_reachability, np.float32(epsilon))
        scores[:, j] = (
            np.asarray(lrd[ids], dtype=np.float32).mean(axis=1) / query_lrd
        ).astype(np.float32)
    return scores


def read_features(batch, selected):
    frame = batch.to_pandas()
    X = frame[selected].to_numpy(dtype=np.float32)
    y = frame["Label"].to_numpy(dtype=np.uint8)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values found.")
    return X, y


def make_training_mean_reach(index, X_train, kdist, folder, feature_count):
    path = folder / "training_mean_reachability.npy"
    state_path = folder / "training_reachability_checkpoint.json"
    n = len(X_train)
    if path.exists() and state_path.exists():
        state = load_json(state_path)
        if state.get("complete") and state.get("rows") == n:
            log(f"Loaded completed training reachability for {feature_count} features.")
            return np.load(path, mmap_mode="r")
    start = 0
    mode = "w+"
    if path.exists() and state_path.exists():
        state = load_json(state_path)
        if state.get("rows") != n:
            raise ValueError("Training reachability checkpoint row count mismatch.")
        start = int(state.get("next_row", 0))
        mode = "r+"
    mean_reach = np.lib.format.open_memmap(path, mode=mode, dtype=np.float32, shape=(n,))
    for pos in range(start, n, BATCH):
        end = min(pos + BATCH, n)
        ids, distances = search_neighbours(index, X_train[pos:end], np.arange(pos, end))
        reach = np.maximum(distances, np.asarray(kdist[ids], dtype=np.float32))
        mean_reach[pos:end] = reach.mean(axis=1).astype(np.float32)
        mean_reach.flush()
        save_json(state_path, {"rows": n, "next_row": end, "complete": end == n})
        log(f"{feature_count} features: training reachability {end:,}/{n:,}")
    return mean_reach


def make_lrd_arrays(mean_reach, folder, epsilons):
    arrays = []
    n = len(mean_reach)
    for name, epsilon in zip(SCENARIOS, epsilons):
        path = folder / f"training_lrd_{name}.npy"
        if path.exists():
            arr = np.load(path, mmap_mode="r")
            if len(arr) != n:
                raise ValueError(f"LRD artifact size mismatch: {path}")
        else:
            arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n,))
            for pos in range(0, n, BATCH):
                end = min(pos + BATCH, n)
                arr[pos:end] = 1.0 / np.maximum(
                    np.asarray(mean_reach[pos:end], dtype=np.float32), np.float32(epsilon)
                )
            arr.flush()
        arrays.append(arr)
    return arrays


def score_validation(index, selected, folder, count, kdist, lrd_arrays, epsilons, benign_rows):
    scores_path = folder / "validation_benign_scores.npy"
    state_path = folder / "validation_checkpoint.json"
    n_rows = pq.ParquetFile(VALIDATION_FILE).metadata.num_rows
    shape = (benign_rows, len(SCENARIOS))
    start_row = 0
    benign_start = 0
    if scores_path.exists() and state_path.exists():
        state = load_json(state_path)
        if state.get("complete"):
            return np.load(scores_path, mmap_mode="r")
        start_row, benign_start = int(state["next_row"]), int(state["benign_rows"])
        scores = np.lib.format.open_memmap(scores_path, mode="r+", dtype=np.float32, shape=shape)
    else:
        scores = np.lib.format.open_memmap(scores_path, mode="w+", dtype=np.float32, shape=shape)
    position = 0
    benign_position = 0
    parquet = pq.ParquetFile(VALIDATION_FILE)
    for batch in parquet.iter_batches(batch_size=BATCH, columns=selected + ["Label"]):
        X, y = read_features(batch, selected)
        end = position + len(X)
        if end <= start_row:
            benign_position += int(np.count_nonzero(y == 0))
            position = end
            del X, y
            continue
        if position != start_row:
            raise ValueError("Validation checkpoint is not on a parquet batch boundary.")
        if benign_position != benign_start:
            raise ValueError("Validation benign-row checkpoint does not align.")
        batch_scores = score_batch(index, X, kdist, lrd_arrays, epsilons)
        mask = y == 0
        count_benign = int(mask.sum())
        scores[benign_position:benign_position + count_benign] = batch_scores[mask]
        benign_position += count_benign
        position = end
        scores.flush()
        save_json(state_path, {
            "next_row": position, "benign_rows": benign_position,
            "complete": position == n_rows
        })
        start_row, benign_start = position, benign_position
        if position % 500000 == 0 or position == n_rows:
            log(f"{count} features: validation {position:,}/{n_rows:,}; benign {benign_position:,}/{benign_rows:,}")
        del X, y, batch_scores
    if position != n_rows or benign_position != benign_rows:
        raise ValueError("Validation row totals do not match metadata.")
    return scores


def score_test(index, selected, folder, count, kdist, lrd_arrays, epsilons, test_rows):
    scores_path = folder / "test_sensitivity_scores.npy"
    state_path = folder / "test_sensitivity_checkpoint.json"
    n_rows = test_rows
    shape = (n_rows, len(SCENARIOS))
    start_row = 0
    if scores_path.exists() and state_path.exists():
        state = load_json(state_path)
        if state.get("complete"):
            return np.load(scores_path, mmap_mode="r")
        start_row = int(state["next_row"])
        scores = np.lib.format.open_memmap(scores_path, mode="r+", dtype=np.float32, shape=shape)
    else:
        scores = np.lib.format.open_memmap(scores_path, mode="w+", dtype=np.float32, shape=shape)
    position = 0
    parquet = pq.ParquetFile(TEST_FILE)
    for batch in parquet.iter_batches(batch_size=BATCH, columns=selected + ["Label"]):
        X, y = read_features(batch, selected)
        end = position + len(X)
        if end <= start_row:
            position = end
            del X, y
            continue
        if position != start_row:
            raise ValueError("Test checkpoint is not on a parquet batch boundary.")
        batch_scores = score_batch(index, X, kdist, lrd_arrays, epsilons)
        scores[position:end] = batch_scores
        position = end
        scores.flush()
        save_json(state_path, {"next_row": position, "complete": position == n_rows})
        start_row = position
        if position % 500000 == 0 or position == n_rows:
            log(f"{count} features: test {position:,}/{n_rows:,}")
        del X, y, batch_scores
    if position != n_rows:
        raise ValueError("Test row total does not match metadata.")
    return scores


def metrics_for_variant(y, scores, threshold):
    predictions = np.asarray(scores > threshold, dtype=np.uint8)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "Threshold": float(threshold),
        "Test_Records": int(len(y)),
        "Accuracy": float(accuracy_score(y, predictions)),
        "Precision": float(precision_score(y, predictions, zero_division=0)),
        "Recall": float(recall_score(y, predictions, zero_division=0)),
        "F1": float(f1_score(y, predictions, zero_division=0)),
        "FPR": float(fp / (fp + tn)),
        "ROC_AUC": float(roc_auc_score(y, scores)),
        "PR_AUC": float(average_precision_score(y, scores)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def run_one(count, ranking, train_rows, benign_val_rows, test_rows):
    selected = ranking[:count]
    source = SOURCE_RESULTS / f"features_{count}"
    folder = RESULTS / f"features_{count}"
    folder.mkdir(parents=True, exist_ok=True)
    log(f"\n=== LOF zero-distance sensitivity: {count} features ===")
    log("Features: " + ", ".join(selected))

    for filename in ["index_state.json", "k_distance_state.json", "lrd_state.json", "test_scoring_state.json"]:
        state_file = source / filename
        if not state_file.exists() or not load_json(state_file).get("complete"):
            raise ValueError(f"Source experiment is incomplete: {state_file}")
    index_state = load_json(source / "index_state.json")
    if index_state.get("records") != train_rows or index_state.get("dimensions") != count:
        raise ValueError(f"Saved index metadata does not match feature count {count}.")
    kdist_path = source / "training_k_distance.npy"
    if not kdist_path.exists():
        raise FileNotFoundError(kdist_path)
    kdist = np.load(kdist_path, mmap_mode="r")
    X_train_frame = pq.read_table(TRAIN_FILE, columns=selected + ["Label"]).to_pandas()
    if len(X_train_frame) != train_rows or not np.all(X_train_frame["Label"].to_numpy() == 0):
        raise ValueError("Training split row count or benign-only check failed.")
    X_train = X_train_frame[selected].to_numpy(dtype=np.float32)
    if not np.isfinite(X_train).all():
        raise ValueError("Non-finite training features found.")
    index = hnswlib.Index(space="l2", dim=count)
    index.load_index(str(source / "lof_hnsw_index.bin"), max_elements=train_rows)
    index.set_ef(EF_SEARCH)
    index.set_num_threads(THREADS)

    mean_reach = make_training_mean_reach(index, X_train, kdist, folder, count)
    positive = np.asarray(mean_reach[np.asarray(mean_reach) > 0], dtype=np.float32)
    if not len(positive):
        raise ValueError("No positive training mean-reachability values; sensitivity floors undefined.")
    epsilons = [
        BASELINE_EPSILON,
        float(np.quantile(positive, 0.001)),
        float(np.quantile(positive, 0.01)),
    ]
    if epsilons[1] <= 0 or epsilons[2] <= 0:
        raise ValueError("Data-derived epsilon floors must be positive.")
    zero_kdist = int(np.count_nonzero(np.asarray(kdist) == 0))
    capped_baseline_lrd = int(np.count_nonzero(np.asarray(mean_reach) < BASELINE_EPSILON))
    log(f"Zero training k-distances: {zero_kdist:,}/{train_rows:,}")
    log(f"Baseline-floored training LRD rows: {capped_baseline_lrd:,}/{train_rows:,}")
    log(f"Epsilon values: production={epsilons[0]:.12g}, p0.1={epsilons[1]:.12g}, p1={epsilons[2]:.12g}")
    save_json(folder / "sensitivity_configuration.json", {
        "model": "saved HNSW Approximate LOF",
        "feature_count": count,
        "features": selected,
        "training_records": train_rows,
        "validation_records": pq.ParquetFile(VALIDATION_FILE).metadata.num_rows,
        "validation_benign_records": benign_val_rows,
        "test_records": test_rows,
        "neighbors": K,
        "target_validation_fpr": TARGET_FPR,
        "epsilon_scenarios": dict(zip(SCENARIOS, epsilons)),
        "data_derived_floor_rule": "0.1st and 1st percentiles of positive training mean reachability",
        "zero_training_k_distances": zero_kdist,
        "training_rows_below_production_epsilon": capped_baseline_lrd,
        "records_sampled": False,
        "models_retrained": False,
    })
    lrd_arrays = make_lrd_arrays(mean_reach, folder, epsilons)
    benign_scores = score_validation(
        index, selected, folder, count, kdist, lrd_arrays, epsilons, benign_val_rows
    )
    thresholds = [float(np.quantile(benign_scores[:, j], 1 - TARGET_FPR)) for j in range(3)]
    actual_fprs = [float(np.mean(benign_scores[:, j] > thresholds[j])) for j in range(3)]
    log("Validation thresholds: " + ", ".join(f"{s}={v:.12g}" for s, v in zip(SCENARIOS, thresholds)))

    test_scores = score_test(index, selected, folder, count, kdist, lrd_arrays, epsilons, test_rows)
    saved_labels = np.load(source / "test_labels.npy", mmap_mode="r")
    if len(saved_labels) != test_rows:
        raise ValueError("Saved test label row count mismatch.")
    old_metrics = load_json(source / "test_metrics.json")
    variant_rows = []
    for j, scenario in enumerate(SCENARIOS):
        metrics = metrics_for_variant(saved_labels, test_scores[:, j], thresholds[j])
        metrics.update({
            "Model": "Approximate_LOF",
            "Feature_Count": count,
            "Features": selected,
            "Scenario": scenario,
            "Epsilon": epsilons[j],
            "Validation_FPR": actual_fprs[j],
            "Zero_Training_K_Distance_Rows": zero_kdist,
            "Training_LRD_Capped_Rows": capped_baseline_lrd,
        })
        if j == 0:
            checks = {
                "Threshold_matches_saved": bool(np.isclose(metrics["Threshold"], old_metrics["Threshold"], rtol=1e-6, atol=1e-7)),
                "TN_matches_saved": metrics["TN"] == old_metrics["TN"],
                "FP_matches_saved": metrics["FP"] == old_metrics["FP"],
                "FN_matches_saved": metrics["FN"] == old_metrics["FN"],
                "TP_matches_saved": metrics["TP"] == old_metrics["TP"],
            }
            metrics["production_reproduction_checks"] = checks
            if not all(checks.values()):
                raise ValueError(f"Production baseline reproduction failed for {count} features: {checks}")
        variant_rows.append(metrics)
        log(f"{count} features {scenario}: recall={metrics['Recall']:.6f}, FPR={metrics['FPR']:.6f}, ROC_AUC={metrics['ROC_AUC']:.6f}, PR_AUC={metrics['PR_AUC']:.6f}")

    result_path = folder / "sensitivity_results.csv"
    pd.DataFrame(variant_rows).to_csv(result_path, index=False)
    save_json(folder / "sensitivity_results.json", {"results": variant_rows})
    return variant_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="resume checkpoints in the new output folder")
    args = parser.parse_args()
    if RESULTS.exists() and not args.resume:
        raise FileExistsError(f"Output exists; pass --resume to continue safely: {RESULTS}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_rows = pq.ParquetFile(TRAIN_FILE).metadata.num_rows
    val_rows = pq.ParquetFile(VALIDATION_FILE).metadata.num_rows
    test_rows = pq.ParquetFile(TEST_FILE).metadata.num_rows
    ranking_frame = pd.read_csv(RANKING_FILE)
    ranking = ranking_frame.sort_values("Combined_Rank")["Feature"].tolist()
    if len(ranking) != len(FEATURES_ALL) or set(ranking) != set(FEATURES_ALL):
        raise ValueError("Saved reduced-feature ranking does not contain the expected 39 features.")
    val_labels = pq.read_table(VALIDATION_FILE, columns=["Label"])["Label"].to_numpy()
    benign_val_rows = int(np.count_nonzero(val_labels == 0))
    del val_labels
    config = {
        "train_records": train_rows, "validation_records": val_rows,
        "validation_benign_records": benign_val_rows, "test_records": test_rows,
        "features": FEATURE_COUNTS, "batch_size": BATCH,
        "scenarios": SCENARIOS, "records_sampled": False,
    }
    config_path = RESULTS / "run_configuration.json"
    if config_path.exists():
        if load_json(config_path) != config:
            raise ValueError("Existing audit output configuration differs; refusing to resume.")
    else:
        save_json(config_path, config)
    summary_rows = []
    for count in FEATURE_COUNTS:
        existing = RESULTS / f"features_{count}" / "sensitivity_results.csv"
        if existing.exists():
            rows = pd.read_csv(existing).to_dict(orient="records")
            summary_rows.extend(rows)
            log(f"Reusing complete sensitivity results for {count} features.")
            continue
        rows = run_one(count, ranking, train_rows, benign_val_rows, test_rows)
        summary_rows.extend(rows)
        pd.DataFrame(summary_rows).to_csv(RESULTS / "combined_sensitivity_results.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS / "combined_sensitivity_results.csv", index=False)
    save_json(RESULTS / "audit_summary.json", {"results": summary_rows, "complete": True})
    log("All reduced LOF sensitivity scenarios completed on full training, validation, and test splits.")


if __name__ == "__main__":
    main()
