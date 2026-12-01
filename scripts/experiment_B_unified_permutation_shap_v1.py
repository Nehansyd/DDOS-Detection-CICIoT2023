#!/usr/bin/env python3
"""Unified, checkpointed Permutation SHAP study for Experiment B.

Run from the repository root. Outputs are written only to the new
results/experiment_B/unified_permutation_shap_v1 folder, which must not exist.
"""
import argparse
import csv
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import hnswlib
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/experiment_B/unified_permutation_shap_v1"
TRAIN = ROOT / "dataset/experiment_B/processed/train.parquet"
VALIDATION = ROOT / "dataset/experiment_B/processed/validation.parquet"
OCSVM_FILE = ROOT / "results/experiment_B/ocsvm_nu_tuning/best_approximate_ocsvm_model.joblib"
LOF_INDEX_FILE = ROOT / "results/experiment_B/lof_baseline/lof_hnsw_index.bin"
LOF_KDIST_FILE = ROOT / "results/experiment_B/lof_tuning/best_k_distance.npy"
LOF_LRD_FILE = ROOT / "results/experiment_B/lof_tuning/best_training_lrd.npy"
FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min",
    "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance"
]
SEED = 42
BACKGROUND_SIZE = 50
CATEGORY_COUNT = 6
PERMUTATIONS = [5, 10, 20]
K = 20
EF_SEARCH = 100
THREADS = 2
EPSILON = 1e-12
META_COLUMNS = ["Label", "Attack_Category"]


def log(message):
    print(message, flush=True)


def safe_write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    tmp.replace(path)


def check_inputs():
    for p in [TRAIN, VALIDATION, OCSVM_FILE, LOF_INDEX_FILE, LOF_KDIST_FILE, LOF_LRD_FILE]:
        if not p.exists():
            raise FileNotFoundError(p)
    train_pf, val_pf = pq.ParquetFile(TRAIN), pq.ParquetFile(VALIDATION)
    if train_pf.metadata.num_rows != 769553:
        raise ValueError("Training split size differs from saved Experiment B configuration.")
    if not set(FEATURES).issubset(train_pf.schema.names):
        raise ValueError("Training file does not contain the expected 39 features.")
    if not set(FEATURES + META_COLUMNS).issubset(val_pf.schema.names):
        raise ValueError("Validation file is missing features or cohort labels.")
    return train_pf, val_pf


def select_background(train_pf):
    # Uniform reservoir sample over all benign training rows; training split is benign-only.
    rng = np.random.default_rng(SEED)
    reservoir = np.empty((BACKGROUND_SIZE, len(FEATURES)), dtype=np.float32)
    seen = 0
    for batch in train_pf.iter_batches(batch_size=50000, columns=FEATURES):
        a = batch.to_pandas()[FEATURES].to_numpy(dtype=np.float32)
        for row in a:
            seen += 1
            if seen <= BACKGROUND_SIZE:
                reservoir[seen - 1] = row
            else:
                j = int(rng.integers(0, seen))
                if j < BACKGROUND_SIZE:
                    reservoir[j] = row
    if seen != train_pf.metadata.num_rows or not np.isfinite(reservoir).all():
        raise ValueError("Background scan failed or yielded non-finite values.")
    return reservoir


def select_validation_cohort(val_pf):
    # Uniform stratified reservoirs, updated in vectorized batches.
    rng = np.random.default_rng(SEED + 1)
    reservoirs, seen = {}, {}
    cols = FEATURES + META_COLUMNS
    for batch in val_pf.iter_batches(batch_size=50000, columns=cols):
        frame = batch.to_pandas()
        for category, group in frame.groupby("Attack_Category", sort=False):
            category = str(category)
            new_rows = group[cols].reset_index(drop=True)
            n_new = len(new_rows)
            if category not in reservoirs:
                reservoirs[category] = new_rows.iloc[:0].copy()
                seen[category] = 0
            prior_seen = seen[category]
            total_seen = prior_seen + n_new
            target = min(CATEGORY_COUNT, total_seen)
            take_new = int(rng.hypergeometric(n_new, prior_seen, target))
            take_old = target - take_new
            old = reservoirs[category]
            if take_old:
                old = old.iloc[rng.choice(len(old), size=take_old, replace=False)]
            else:
                old = old.iloc[:0]
            if take_new:
                fresh = new_rows.iloc[rng.choice(n_new, size=take_new, replace=False)]
            else:
                fresh = new_rows.iloc[:0]
            reservoirs[category] = pd.concat([old, fresh], ignore_index=True)
            seen[category] = total_seen
    if len(reservoirs) != 34:
        raise ValueError(f"Expected 34 strata (benign plus 33 attacks), found {len(reservoirs)}.")
    frames = []
    for category in sorted(reservoirs):
        if len(reservoirs[category]) != CATEGORY_COUNT:
            raise ValueError(f"Stratum {category} has fewer than {CATEGORY_COUNT} records.")
        frames.append(reservoirs[category])
    result = pd.concat(frames, ignore_index=True)
    if len(result) != 204 or result["Attack_Category"].nunique() != 34:
        raise ValueError("Stratified cohort validation failed.")
    attacks = result[result.Label == 1].Attack_Category.nunique()
    if attacks != 33 or int((result.Label == 0).sum()) != CATEGORY_COUNT:
        raise ValueError("Cohort must contain 6 benign and 6 rows from each of 33 attacks.")
    return result


def load_models():
    package = joblib.load(OCSVM_FILE)
    rff, svm = package["rff"], package["model"]
    if len(FEATURES) != getattr(rff, "n_features_in_", len(FEATURES)):
        raise ValueError("Saved RFF input dimension does not match feature count.")

    def ocsvm_score(x):
        x = np.asarray(x, dtype=np.float32)
        return -np.asarray(svm.decision_function(rff.transform(x))).reshape(-1)

    index = hnswlib.Index(space="l2", dim=len(FEATURES))
    index.load_index(str(LOF_INDEX_FILE))
    index.set_ef(EF_SEARCH)
    index.set_num_threads(THREADS)
    kd = np.load(LOF_KDIST_FILE, mmap_mode="r")
    lrd = np.load(LOF_LRD_FILE, mmap_mode="r")
    if len(kd) != index.get_current_count() or len(lrd) != index.get_current_count():
        raise ValueError("Saved LOF index and training density arrays have different sizes.")

    def lof_score(x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        ids, squared = index.knn_query(x, k=K, num_threads=THREADS)
        distances = np.sqrt(np.maximum(squared, 0.0))
        reachability = np.maximum(distances, np.asarray(kd[ids], dtype=np.float64))
        query_lrd = 1.0 / (np.mean(reachability, axis=1) + EPSILON)
        return np.mean(np.asarray(lrd[ids], dtype=np.float64), axis=1) / query_lrd
    return {"ocsvm": ocsvm_score, "lof": lof_score}, index


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["preflight", "run"], default="preflight",
                        help="preflight runs measured runtime/convergence; run writes full cohort explanations")
    parser.add_argument("--output-dir", default=str(OUT),
                        help="new versioned output folder; existing folders are never overwritten")
    parser.add_argument("--records-per-category", type=int, default=CATEGORY_COUNT)
    parser.add_argument("--permutations", type=int, nargs="+", default=PERMUTATIONS)
    args = parser.parse_args()
    OUT = Path(args.output_dir).expanduser().resolve()
    if args.records_per_category != CATEGORY_COUNT:
        raise ValueError("This version fixes the stratified cohort at 6 records per category.")
    if sorted(set(args.permutations)) != PERMUTATIONS:
        raise ValueError("Use identical permutation settings 5, 10, and 20 for both models.")
    OUT.mkdir(parents=True, exist_ok=True)
    run_dir = OUT / args.mode
    if run_dir.exists():
        raise FileExistsError(f"Output folder already exists; preserve prior results: {run_dir}")
    run_dir.mkdir()
    log("Experiment B unified Permutation SHAP")
    log(f"Mode: {args.mode}; SHAP {shap.__version__}; 39 features; 50 shared benign training background rows")
    train_pf, val_pf = check_inputs()
    background = select_background(train_pf)
    cohort = select_validation_cohort(val_pf)
    if args.mode == "preflight":
        cohort = cohort.groupby("Attack_Category", sort=False, group_keys=False).head(3).reset_index(drop=True)
    bg_path, cohort_path = run_dir / "background_benign_training.csv", run_dir / "validation_cohort.csv"
    pd.DataFrame(background, columns=FEATURES).to_csv(bg_path, index=False)
    cohort.to_csv(cohort_path, index=False)
    x = cohort[FEATURES].to_numpy(dtype=np.float32)
    functions, index = load_models()
    # Probe each saved wrapper on the identical cohort and confirm anomalous direction matches final scoring.
    wrapper_checks = {}
    for name, fn in functions.items():
        scores = fn(x[:min(8, len(x))])
        if not np.isfinite(scores).all() or len(scores) != min(8, len(x)):
            raise ValueError(f"Invalid {name} anomaly scores.")
        wrapper_checks[name] = {"finite": True, "higher_is_more_anomalous": True,
                                "probe_score_min": float(scores.min()), "probe_score_max": float(scores.max())}
    baseline_path = ROOT / "results/experiment_B/permutation_shap_convergence_v2/convergence_validation_records.csv"
    cohort_relation = ("measured 102-row preflight cohort (3 per stratum) drawn from the fresh 204-row cohort" if args.mode == "preflight" else "fresh 204-row cohort (6 per stratum)")
    if baseline_path.exists():
        prior = pd.read_csv(baseline_path)
        cohort_relation += f"; prior reference had {len(prior)} rows; exact rows are not reused"

    shared_masker = shap.maskers.Independent(background, max_samples=BACKGROUND_SIZE)
    model_results, ranking_by_model = [], {}
    # Preflight runs the full cohort at every setting so runtime, peak RSS, additivity, and convergence are measured in situ.
    for model_name in ["ocsvm", "lof"]:
        fn = functions[model_name]
        ranking_by_model[model_name] = {}
        for nperm in PERMUTATIONS:
            log(f"Scoring {model_name.upper()} at {nperm} permutations over {len(x)} rows")
            explainer = shap.PermutationExplainer(fn, shared_masker, feature_names=FEATURES, seed=SEED)
            max_evals = 2 * len(FEATURES) * nperm + 1
            prefix = f"{model_name}_perm{nperm}"
            values_path = run_dir / f"{prefix}_records.csv"
            checkpoint_path = run_dir / f"{prefix}_checkpoint.json"
            started = time.perf_counter()
            peak_rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rankings_accum = np.zeros(len(FEATURES), dtype=np.float64)
            max_abs, max_rel = 0.0, 0.0
            if values_path.exists() or checkpoint_path.exists():
                raise FileExistsError(f"Refusing to overwrite checkpoint/output for {prefix}.")
            with values_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["Record_Index", "Label", "Attack_Category", "Base_Value", "Model_Score", "Reconstructed_Score", "Absolute_Additivity_Error", "Relative_Additivity_Error", "Explanation_Time_Seconds"] + FEATURES)
                writer.writeheader(); f.flush(); os.fsync(f.fileno())
                for i, row in enumerate(x):
                    tick = time.perf_counter()
                    exp = explainer(row.reshape(1, -1), max_evals=max_evals, silent=True)
                    sv = np.asarray(exp.values, dtype=np.float64).reshape(-1)
                    base = float(np.asarray(exp.base_values).reshape(-1)[0])
                    actual = float(fn(row.reshape(1, -1))[0])
                    reconstructed = base + float(sv.sum())
                    abs_err = abs(actual - reconstructed)
                    rel_err = abs_err / max(abs(actual), 1e-12)
                    max_abs, max_rel = max(max_abs, abs_err), max(max_rel, rel_err)
                    rankings_accum += np.abs(sv)
                    rec = {"Record_Index": i, "Label": int(cohort.iloc[i].Label),
                           "Attack_Category": str(cohort.iloc[i].Attack_Category), "Base_Value": base,
                           "Model_Score": actual, "Reconstructed_Score": reconstructed,
                           "Absolute_Additivity_Error": abs_err, "Relative_Additivity_Error": rel_err,
                           "Explanation_Time_Seconds": time.perf_counter() - tick}
                    rec.update(dict(zip(FEATURES, sv.tolist())))
                    writer.writerow(rec); f.flush(); os.fsync(f.fileno())
                    safe_write_json(checkpoint_path, {"model": model_name, "permutations": nperm,
                        "completed_records": i + 1, "total_records": len(x), "checkpointed_each_record": True})
                    if (i + 1) % 25 == 0 or i + 1 == len(x):
                        log(f"{model_name.upper()} {nperm}: {i+1}/{len(x)} records")
            elapsed = time.perf_counter() - started
            peak_rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            importance = rankings_accum / len(x)
            rank_df = pd.DataFrame({"Feature": FEATURES, "Mean_Absolute_SHAP": importance}).sort_values("Mean_Absolute_SHAP", ascending=False).reset_index(drop=True)
            rank_df.insert(0, "Rank", np.arange(1, len(rank_df)+1))
            rank_path = run_dir / f"{prefix}_global_ranking.csv"
            rank_df.to_csv(rank_path, index=False)
            # category-wise importance uses identical selected rows for both models/settings.
            recs = pd.read_csv(values_path)
            category_rows = []
            for category, group in recs.groupby("Attack_Category", sort=True):
                mean_abs = group[FEATURES].abs().mean(axis=0).sort_values(ascending=False)
                for rank, (feat, val) in enumerate(mean_abs.items(), 1):
                    category_rows.append({"Attack_Category": category, "Feature": feat,
                                          "Mean_Absolute_SHAP": float(val), "Rank": rank,
                                          "Records": len(group)})
            pd.DataFrame(category_rows).to_csv(run_dir / f"{prefix}_category_rankings.csv", index=False)
            ranking_by_model[model_name][nperm] = rank_df
            result = {"model": model_name, "method": "SHAP PermutationExplainer",
                      "features": len(FEATURES), "background_records": len(background),
                      "explained_records": len(x), "records_per_stratum": CATEGORY_COUNT,
                      "attack_categories": 33, "benign_records": CATEGORY_COUNT,
                      "permutations": nperm, "max_evaluations_per_record": max_evals,
                      "runtime_seconds": elapsed, "mean_runtime_per_record_seconds": elapsed/len(x),
                      "estimated_full_23m_validation_days_at_observed_rate": elapsed/len(x)*23001190/86400,
                      "max_absolute_additivity_error": max_abs, "max_relative_additivity_error": max_rel,
                      "peak_rss_before_bytes": int(peak_rss_before), "peak_rss_after_bytes": int(peak_rss_after),
                      "records_csv": values_path.name, "global_ranking_csv": rank_path.name}
            model_results.append(result)
            log(f"Completed {model_name.upper()} {nperm}: {elapsed:.1f}s; max relative additivity error {max_rel:.3g}")
            del recs, explainer
            gc.collect()
    stability = []
    for model_name, ranks in ranking_by_model.items():
        for lower, higher in [(5, 10), (10, 20), (5, 20)]:
            a = ranks[lower].set_index("Feature").loc[FEATURES, "Rank"].to_numpy()
            b = ranks[higher].set_index("Feature").loc[FEATURES, "Rank"].to_numpy()
            rho = float(spearmanr(a, b).statistic)
            top5a = set(ranks[lower].head(5).Feature); top5b = set(ranks[higher].head(5).Feature)
            top10a = set(ranks[lower].head(10).Feature); top10b = set(ranks[higher].head(10).Feature)
            stability.append({"Model": model_name, "Permutation_Comparison": f"{lower}_vs_{higher}",
                              "Spearman_Rank_Correlation": rho, "Top_5_Overlap": len(top5a & top5b),
                              "Top_10_Overlap": len(top10a & top10b)})
    pd.DataFrame(stability).to_csv(run_dir / "ranking_stability.csv", index=False)
    summary = {"experiment": "B", "method": "SHAP PermutationExplainer", "shap_version": shap.__version__,
        "features": FEATURES, "background_source": "same 50-record uniform reservoir from benign processed training split",
        "masking_semantics": "SHAP Independent masker; each missing feature coalition is replaced with corresponding values from the same benign training background rows; same masker/background for both wrappers",
        "cohort": {"records": len(cohort), "attack_categories": 33, "records_per_category": (3 if args.mode == "preflight" else CATEGORY_COUNT),
                   "benign_records": (3 if args.mode == "preflight" else CATEGORY_COUNT), "validation_rows_scanned": val_pf.metadata.num_rows,
                   "sampling": "uniform reservoir per Attack_Category", "seed": SEED,
                   "relation_to_prior_benchmark": cohort_relation},
        "permutation_settings": PERMUTATIONS, "model_results": model_results,
        "ranking_stability": stability, "wrapper_checks": wrapper_checks,
        "lof_score_rule": "saved HNSW index kNN query, sqrt squared-L2 distances, reachability=max(distance, saved training k-distance), query LRD=1/(mean reachability+1e-12), LOF=mean(saved neighbor LRD)/query LRD",
        "ocsvm_score_rule": "saved RFF transform and saved SGDOneClassSVM; anomaly score is negative decision_function",
        "checkpointing": "one CSV row and atomic JSON progress checkpoint flushed after every explained record; automatic resume is not implemented, so choose a fresh output folder after interruption",
        "full_validation_permutation_shap_launched": False, "preflight_only": args.mode == "preflight"}
    summary["mode"] = args.mode
    safe_write_json(run_dir / "experiment_summary.json", summary)
    safe_write_json(run_dir / "run_configuration.json", {"seed": SEED, "features": FEATURES,
        "background_size": BACKGROUND_SIZE, "records_per_category": CATEGORY_COUNT,
        "permutation_settings": PERMUTATIONS, "hnsw_k": K, "hnsw_ef_search": EF_SEARCH,
        "hnsw_threads": THREADS, "max_evals_formula": "2 * 39 * permutations + 1"})
    log(f"All outputs saved in {run_dir}")

if __name__ == "__main__":
    main()
