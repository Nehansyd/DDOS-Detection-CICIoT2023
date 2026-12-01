"""Independent, sample-based LOF scoring parity audit for Experiment B.

Run from the project root with: python3 scripts/experiment_B_lof_scoring_parity_audit_v1.py
This reads saved references and datasets; it does not train, overwrite, or rescore full datasets.
"""
import csv
import json
from pathlib import Path

import hnswlib
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/experiment_B"
DATA = ROOT / "dataset/experiment_B/processed"
OUT = BASE / "lof_scoring_parity_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
K = 20
EPS = 1e-12
TOL = 2e-5
THREADS = 2
FULL_FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number", "syn_flag_number",
    "rst_flag_number", "psh_flag_number", "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP",
    "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min",
    "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance"
]


def sample_ids(n, count=64):
    fixed = np.array([0, 1, 7, 31, 127, 1023, n // 4, n // 2, (3 * n) // 4, n - 2, n - 1], dtype=np.int64)
    rng = np.random.default_rng(20261110)
    random = rng.choice(n, size=min(count, n), replace=False)
    return np.unique(np.concatenate((fixed, random)))


def read_rows(path, columns, ids):
    ids = np.asarray(ids, dtype=np.int64)
    output = np.empty((len(ids), len(columns)), dtype=np.float32)
    lookup = {int(v): i for i, v in enumerate(ids)}
    pos = 0
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=50000, columns=columns):
        stop = pos + batch.num_rows
        selected = [v for v in ids if pos <= v < stop]
        if selected:
            arr = batch.select(columns).to_pandas().to_numpy(dtype=np.float32, copy=False)
            for rid in selected:
                output[lookup[int(rid)]] = arr[int(rid) - pos]
        pos = stop
        if pos > ids[-1]:
            break
    if np.isnan(output).any():
        raise RuntimeError(f"Failed to read all requested rows from {path}")
    return output


def search(index, X, k):
    ids, d2 = index.knn_query(X, k=k, num_threads=THREADS)
    return ids.astype(np.int64), np.sqrt(np.maximum(d2, 0)).astype(np.float32)


def score_from(ids, distances, kdist, lrd, floor_style):
    reach = np.maximum(distances, np.asarray(kdist[ids], dtype=np.float32))
    mean = reach.mean(axis=1)
    query_lrd = 1.0 / (np.maximum(mean, EPS) if floor_style == "max" else mean + EPS)
    return (np.asarray(lrd[ids], dtype=np.float64).mean(axis=1) / query_lrd).astype(np.float32)


def reduced_source_search(index, X, row_ids=None):
    """Faithfully reproduce the reduced script's swapped return-value variables."""
    total = index.get_current_count()
    search_k = min(K + 32, total)
    while True:
        index.set_ef(max(100, search_k))
        distances, neighbours = index.knn_query(X, k=search_k, num_threads=THREADS)
        neighbours = np.asarray(neighbours, dtype=np.int64)
        distances = np.asarray(distances, dtype=np.float32)
        out_ids = np.empty((len(X), K), dtype=np.int64)
        out_distances = np.empty((len(X), K), dtype=np.float32)
        failed = False
        for i in range(len(X)):
            valid = (neighbours[i] >= 0) & np.isfinite(distances[i])
            if row_ids is not None:
                valid &= neighbours[i] != row_ids[i]
            chosen = np.flatnonzero(valid)[:K]
            if len(chosen) < K:
                failed = True
                break
            out_ids[i] = neighbours[i, chosen]
            out_distances[i] = np.sqrt(np.maximum(distances[i, chosen], 0))
        if not failed:
            return out_ids, out_distances
        if search_k >= total:
            raise RuntimeError("Reduced source path could not obtain K entries")
        search_k = min(total, search_k * 2)


def v4_search(index, X, row_ids=None):
    """Reproduce the search used to create v4 reduced-feature reference arrays."""
    ids, distances = search(index, X, min(K + 1, index.get_current_count()))
    out_ids = np.empty((len(X), K), dtype=np.int64)
    out_dist = np.empty((len(X), K), dtype=np.float32)
    for i in range(len(X)):
        keep = ids[i] >= 0
        if row_ids is not None:
            keep &= ids[i] != row_ids[i]
        chosen = np.flatnonzero(keep)[:K]
        if len(chosen) != K:
            raise RuntimeError("v4 search returned fewer than K usable neighbours")
        out_ids[i], out_dist[i] = ids[i, chosen], distances[i, chosen]
    return out_ids, out_dist


def confusion(scores, labels, threshold, inclusive):
    pred = scores >= threshold if inclusive else scores > threshold
    y = np.asarray(labels).astype(bool)
    return {"TN": int((~y & ~pred).sum()), "FP": int((~y & pred).sum()),
            "FN": int((y & ~pred).sum()), "TP": int((y & pred).sum()),
            "boundary_equal_scores": int(np.count_nonzero(scores == threshold))}


def profile(name, features, folder, index_path, kdist_path, lrd_path, saved_scores_path, threshold, inclusive, reduced_source=False):
    train_path, test_path = DATA / "train.parquet", DATA / "test.parquet"
    ntrain = pq.ParquetFile(train_path).metadata.num_rows
    ntest = pq.ParquetFile(test_path).metadata.num_rows
    tid = sample_ids(ntrain)
    qid = sample_ids(ntest)
    Xtrain = read_rows(train_path, features, tid)
    Xtest = read_rows(test_path, features, qid)
    kdist = np.load(kdist_path, mmap_mode="r")
    lrd = np.load(lrd_path, mmap_mode="r")
    index = hnswlib.Index(space="l2", dim=len(features))
    index.load_index(str(index_path))
    index.set_ef(100)
    index.set_num_threads(THREADS)

    # Verify self exclusion and same-feature saved k-distance/LRD from the tuning procedure.
    nn_ids, nn_dist = search(index, Xtrain, K + 1)
    ref_ids = np.empty((len(tid), K), dtype=np.int64)
    ref_dist = np.empty((len(tid), K), dtype=np.float32)
    for i, row_id in enumerate(tid):
        keep = nn_ids[i] != row_id
        ref_ids[i] = nn_ids[i, keep][:K]
        ref_dist[i] = nn_dist[i, keep][:K]
    self_excluded = bool(np.all(ref_ids != tid[:, None]))
    recomputed_k = ref_dist[:, -1]
    kdiff = np.abs(recomputed_k - np.asarray(kdist[tid]))
    reach = np.maximum(ref_dist, np.asarray(kdist[ref_ids], dtype=np.float32))
    recomputed_lrd = (1.0 / np.maximum(reach.mean(axis=1), EPS)).astype(np.float32)
    ldiff = np.abs(recomputed_lrd - np.asarray(lrd[tid]))

    # Compare direct-K and K+32-expanding query paths on the same fixed query rows.
    direct_ids, direct_dist = search(index, Xtest, K)
    expanded_ids, expanded_dist = search(index, Xtest, min(K + 32, index.get_current_count()))
    expanded_ids, expanded_dist = expanded_ids[:, :K], expanded_dist[:, :K]
    v4_ids, v4_dist = v4_search(index, Xtest)
    same_ids = np.all(direct_ids == expanded_ids)
    same_id_sets = np.array([set(a.tolist()) == set(b.tolist()) for a, b in zip(direct_ids, expanded_ids)])
    ndiff = np.abs(direct_dist - expanded_dist)
    v4_id_sets = np.array([set(a.tolist()) == set(b.tolist()) for a, b in zip(direct_ids, v4_ids)])
    v4_ndiff = np.abs(direct_dist - v4_dist)

    direct_score = score_from(direct_ids, direct_dist, kdist, lrd, "add")
    expanded_score = score_from(expanded_ids, expanded_dist, kdist, lrd, "max")
    faithful_ids, faithful_dist = v4_search(index, Xtest) if reduced_source else (direct_ids, direct_dist)
    faithful_score = score_from(faithful_ids, faithful_dist, kdist, lrd, "max")
    direct_v4_score_diff = np.abs(direct_score - faithful_score)
    saved_scores = np.load(saved_scores_path, mmap_mode="r")
    ref_score = np.asarray(saved_scores[qid], dtype=np.float32)
    score_diff = np.abs(direct_score - ref_score)
    score_diff_expand = np.abs(expanded_score - ref_score)
    source_score_diff = np.abs(faithful_score - ref_score)

    labels = np.load(folder / "test_labels.npy", mmap_mode="r")
    sampled_labels = np.asarray(labels[qid])
    saved_full = np.load(saved_scores_path, mmap_mode="r")
    original_conf = confusion(saved_full, labels, threshold, inclusive)
    alternate_conf = confusion(saved_full, labels, threshold, not inclusive)
    predict = (lambda s: s >= threshold) if inclusive else (lambda s: s > threshold)
    result = {
        "profile": name, "dimensions": len(features), "sample_train_rows": len(tid), "sample_test_rows": len(qid),
        "correct_hnsw_training_self_exclusion_pass": self_excluded,
        "k_distance_max_abs_diff": float(kdiff.max()), "k_distance_pass": bool(kdiff.max() <= TOL),
        "training_lrd_max_abs_diff": float(ldiff.max()), "training_lrd_pass": bool(ldiff.max() <= TOL),
        "direct_vs_expanded_neighbor_ids_identical": bool(same_ids),
        "direct_vs_expanded_neighbor_id_set_match_fraction": float(same_id_sets.mean()),
        "neighbor_distance_max_abs_diff": float(ndiff.max()),
        "direct_K_vs_v4_Kplus1_neighbor_id_set_match_fraction": float(v4_id_sets.mean()),
        "direct_K_vs_v4_Kplus1_distance_max_abs_diff": float(v4_ndiff.max()),
        "direct_K_vs_v4_Kplus1_score_max_relative_diff": float(np.max(direct_v4_score_diff / np.maximum(np.abs(faithful_score), 1.0))),
        "direct_K_vs_v4_Kplus1_sampled_threshold_prediction_flips": int(np.count_nonzero(predict(direct_score) != predict(faithful_score))),
        "faithful_source_sampled_threshold_prediction_flips_vs_saved": int(np.count_nonzero(predict(faithful_score) != predict(ref_score))),
        "saved_test_score_max_abs_diff_direct": float(score_diff.max()),
        "saved_test_score_max_abs_diff_expanded": float(score_diff_expand.max()),
        "saved_test_score_max_abs_diff_faithful_source": float(source_score_diff.max()),
        "correct_hnsw_score_matches_saved_reference": bool(score_diff.max() <= 2e-3 or score_diff_expand.max() <= 2e-3),
        "saved_test_score_max_relative_diff_faithful_source": float(np.max(source_score_diff / np.maximum(np.abs(ref_score), 1.0))),
        "faithful_source_score_matches_saved_reference": bool(np.allclose(faithful_score, ref_score, rtol=2e-6, atol=2e-5)),
        "correct_hnsw_score_matches_saved_reference": bool(np.allclose(direct_score, ref_score, rtol=2e-6, atol=2e-5) or np.allclose(expanded_score, ref_score, rtol=2e-6, atol=2e-5)),
        "score_reference_pass": bool(np.allclose(faithful_score, ref_score, rtol=2e-6, atol=2e-5)),
        "source_search_mapping": "standard labels/distances, K+1 with self exclusion for training" if reduced_source else "standard labels/distances, K direct",
        "threshold": float(threshold), "saved_test_confusion_implementation": original_conf,
        "alternate_boundary_confusion": alternate_conf,
    }
    return result


def main():
    tuning = json.load(open(BASE / "lof_tuning/best_lof_configuration.json"))
    full_out = BASE / "lof_final_test"
    full_cfg = json.load(open(full_out / "lof_configuration.json"))
    full_metrics = json.load(open(full_out / "lof_final_metrics.json"))
    rows = []
    rows.append(profile("full_39", FULL_FEATURES, full_out, BASE / "lof_baseline/lof_hnsw_index.bin",
        BASE / "lof_tuning/best_k_distance.npy", BASE / "lof_tuning/best_training_lrd.npy",
        full_out / "test_scores.npy", float(tuning["Best_Configuration"]["Threshold"]), True))

    for count in (5, 10, 15, 20):
        folder = BASE / f"reduced_feature_comparison_v4/Approximate_LOF/features_{count}"
        summary = json.load(open(folder / "experiment_summary.json"))
        features = summary["Features"]
        rows.append(profile(f"reduced_{count}", features, folder, folder / "lof_hnsw_index.bin",
            folder / "training_k_distance.npy", folder / "training_lrd.npy", folder / "test_scores.npy",
            float(summary["Threshold"]), False, reduced_source=True))

    # Confusion references from saved labels/scores; independently cross-check metadata.
    for row in rows:
        prof = row["profile"]
        if prof == "full_39":
            expected = {k: int(full_metrics[k]) for k in ("TN", "FP", "FN", "TP")}
        else:
            count = int(prof.split("_")[1])
            expected = json.load(open(BASE / f"reduced_feature_comparison_v4/Approximate_LOF/features_{count}/test_metrics.json"))
            expected = {k: int(expected[k]) for k in ("TN", "FP", "FN", "TP")}
        actual = {k: row["saved_test_confusion_implementation"][k] for k in expected}
        row["saved_confusion_matches_metadata"] = actual == expected
        row["metadata_confusion"] = expected

    audit = {
        "audit": "Experiment B LOF scoring parity audit v1",
        "sampling": "fixed boundary rows plus deterministic 64-row seeded sample for train and test per feature set",
        "full_dataset_rescoring": False,
        "retraining": False,
        "comparisons_are_within_feature_configuration": True,
        "source_artifacts": {
            "training_density_generator": "scripts/experiment_B_lof_tuning.py",
            "full_scoring": "scripts/experiment_B_lof_final_test.py",
        "uploaded_reduced_source": "scripts/experiment_B_reduced_feature_comparison_resume.py",
        "saved_reduced_reference_generator": "scripts/experiment_B_reduced_feature_comparison_v4.py",
        },
        "formula_and_boundary_semantics": {
            "full_39_query_lrd": "1 / (mean_reachability + 1e-12)",
            "reduced_query_lrd": "1 / max(mean_reachability, 1e-12)",
            "full_39_prediction": "score >= threshold",
            "reduced_prediction": "score > threshold",
            "full_training_density": "K+1 retrieval then explicit self-ID exclusion; reachability LRD uses max(mean, 1e-12)",
        "uploaded_resume_script_finding": "The uploaded resume script assigns knn_query output as distances, neighbours although hnswlib returns labels, distances; this source file is not the generator for saved v4 reduced references. The v4 generator uses neighbours, distances correctly.",
            "threshold_calibration": "both select 99th percentile/quantile of benign validation scores; original tuning test uses >=, reduced final test uses >",
        },
        "rows": rows,
        "saved_v4_reference_sample_checks_pass": all(r["correct_hnsw_training_self_exclusion_pass"] and r["k_distance_pass"] and r["training_lrd_pass"] and r["score_reference_pass"] and r["saved_confusion_matches_metadata"] for r in rows),
        "uploaded_resume_source_pass": False,
        "overall_audit_pass": False,
    }
    with open(OUT / "audit_summary.json", "w") as f:
        json.dump(audit, f, indent=2)
    with open(OUT / "profile_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    print(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
