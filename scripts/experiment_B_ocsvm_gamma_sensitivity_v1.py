"""Full-data gamma sensitivity for Experiment B's approximate RFF OCSVM.

Run from the project directory:
    python3 scripts/experiment_B_ocsvm_gamma_sensitivity_v1.py

The model is RBFSampler + incremental SGDOneClassSVM, not an exact kernel
One-Class SVM. Each configuration varies gamma only. Training, scoring and
metric arrays are checkpointed for interruption-safe resume.
"""
import csv
import gc
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/experiment_B/processed"
BASE = ROOT / "results/experiment_B"
OUT = BASE / "ocsvm_gamma_sensitivity_v1"
TRAIN_FILE = DATA / "train.parquet"
VALIDATION_FILE = DATA / "validation.parquet"
TEST_FILE = DATA / "test.parquet"
PRODUCTION_MODEL = BASE / "ocsvm_nu_tuning/best_approximate_ocsvm_model.joblib"
PRODUCTION_CONFIG = BASE / "ocsvm_nu_tuning/best_configuration.json"
PRODUCTION_FINAL_CONFIG = BASE / "ocsvm_final_test/ocsvm_configuration.json"
PRODUCTION_METRICS = BASE / "ocsvm_final_test/ocsvm_final_metrics.json"

FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number",
    "psh_flag_number", "ack_flag_number", "ece_flag_number",
    "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP",
    "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP",
    "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG",
    "Std", "Tot size", "IAT", "Number", "Variance",
]

RFF_COMPONENTS = 1024
PRODUCTION_GAMMA = 1.0 / 39.0
NU = 0.01
RANDOM_STATE = 42
TRAIN_BATCH_SIZE = 10000
SCORE_BATCH_SIZE = 20000
TARGET_VALIDATION_FPR = 0.01
EXPECTED_ROWS = {"train": 769553, "validation": 23001190, "test": 23005957}
# A symmetric log2 neighborhood around the saved production gamma.
GAMMA_MULTIPLIERS = (0.25, 0.5, 1.0, 2.0, 4.0)
GAMMAS = tuple(PRODUCTION_GAMMA * m for m in GAMMA_MULTIPLIERS)


def log(message):
    print(message, flush=True)


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot JSON encode {type(value).__name__}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=convert) + "\n")
    os.replace(tmp, path)


def atomic_joblib(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp, compress=0)
    os.replace(tmp, path)


def split_signature(path, expected_rows, gamma):
    st = path.stat()
    return f"gamma-v1:{gamma:.17g}:{expected_rows}:{st.st_size}:{st.st_mtime_ns}"


def gamma_label(gamma):
    return f"gamma_{gamma:.12g}".replace(".", "p")


def open_memmap(path, count, dtype=np.float64):
    if path.exists():
        arr = np.load(path, mmap_mode="r+")
        if arr.shape != (count,) or arr.dtype != np.dtype(dtype):
            raise RuntimeError(f"Existing checkpoint array has wrong shape/dtype: {path}")
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(count,))


def count_rows(path):
    return pq.ParquetFile(path).metadata.num_rows


def check_dataset():
    actual = {
        "train": count_rows(TRAIN_FILE),
        "validation": count_rows(VALIDATION_FILE),
        "test": count_rows(TEST_FILE),
    }
    if actual != EXPECTED_ROWS:
        raise RuntimeError(f"Split row counts differ from inspected Experiment B data: {actual}")
    for path in (TRAIN_FILE, VALIDATION_FILE, TEST_FILE):
        names = set(pq.ParquetFile(path).schema.names)
        missing = set(FEATURES + ["Label"]) - names
        if missing:
            raise RuntimeError(f"Missing columns in {path}: {sorted(missing)}")
    return actual


def validate_saved_production():
    for path in (PRODUCTION_MODEL, PRODUCTION_CONFIG, PRODUCTION_FINAL_CONFIG, PRODUCTION_METRICS):
        if not path.exists():
            raise FileNotFoundError(path)
    tuning_cfg = json.loads(PRODUCTION_CONFIG.read_text())
    final_cfg = json.loads(PRODUCTION_FINAL_CONFIG.read_text())
    saved_metrics = json.loads(PRODUCTION_METRICS.read_text())
    package = joblib.load(PRODUCTION_MODEL)
    if not isinstance(package, dict) or set(("rff", "model")) - set(package):
        raise RuntimeError("Saved model package must contain 'rff' and 'model'.")
    rff, model = package["rff"], package["model"]
    checks = {
        "rff_components": int(rff.n_components) == RFF_COMPONENTS,
        "rff_gamma": bool(np.isclose(rff.gamma, PRODUCTION_GAMMA, rtol=0, atol=1e-15)),
        "rff_seed": int(rff.random_state) == RANDOM_STATE,
        "nu": bool(np.isclose(model.nu, NU, rtol=0, atol=1e-15)),
        "model_type": type(model).__name__ == "SGDOneClassSVM",
        "saved_nu_configuration": int(tuning_cfg["RFF_Components"]) == RFF_COMPONENTS
            and np.isclose(tuning_cfg["Nu"], NU)
            and np.isclose(tuning_cfg["Gamma"], PRODUCTION_GAMMA),
        "saved_final_configuration": int(final_cfg["RFF_Components"]) == RFF_COMPONENTS
            and np.isclose(final_cfg["Nu"], NU)
            and np.isclose(final_cfg["Gamma"], PRODUCTION_GAMMA),
        "feature_order": final_cfg["Feature_Order"] == FEATURES,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Saved production model/config verification failed: {checks}")
    expected_model_settings = {
        "random_state": RANDOM_STATE,
        "shuffle": False,
        "learning_rate": "optimal",
        "fit_intercept": True,
        "average": False,
    }
    actual_model_settings = {k: getattr(model, k, None) for k in expected_model_settings}
    for key, value in expected_model_settings.items():
        if actual_model_settings[key] != value:
            raise RuntimeError(f"Saved production model setting mismatch: {key}={actual_model_settings[key]!r}")
    if int(final_cfg["Batch_Size"]) != SCORE_BATCH_SIZE:
        raise RuntimeError("Final scoring batch size differs from inspected production configuration.")
    return package, tuning_cfg, final_cfg, saved_metrics, checks, actual_model_settings


def fresh_model(gamma):
    transformer = RBFSampler(
        gamma=gamma,
        n_components=RFF_COMPONENTS,
        random_state=RANDOM_STATE,
    )
    model = SGDOneClassSVM(
        nu=NU,
        random_state=RANDOM_STATE,
        shuffle=False,
        learning_rate="optimal",
        fit_intercept=True,
        average=False,
    )
    return transformer, model


def train_gamma(gamma, folder, train_rows):
    label = gamma_label(gamma)
    model_path = folder / "trained_model.joblib"
    completion_path = folder / "training_complete.json"
    checkpoint_path = folder / "training_checkpoint.joblib"
    sig = split_signature(TRAIN_FILE, train_rows, gamma)

    if model_path.exists() and completion_path.exists():
        complete = json.loads(completion_path.read_text())
        if complete.get("signature") != sig:
            raise RuntimeError(f"Training completion signature mismatch for {label}")
        package = joblib.load(model_path)
        return package["rff"], package["model"], float(complete["training_seconds"]), int(complete["training_records"])

    if checkpoint_path.exists():
        state = joblib.load(checkpoint_path)
        if state.get("signature") != sig:
            raise RuntimeError(f"Training checkpoint signature mismatch for {label}")
        transformer, model = state["rff"], state["model"]
        start_at = int(state["next_row"])
        accumulated = float(state.get("elapsed_seconds", 0.0))
        log(f"{label}: resuming training at row {start_at:,}/{train_rows:,}")
    else:
        transformer, model = fresh_model(gamma)
        start_at, accumulated = 0, 0.0

    segment_start = time.monotonic()
    processed = 0
    previous_checkpoint = start_at
    for batch in pq.ParquetFile(TRAIN_FILE).iter_batches(
        batch_size=TRAIN_BATCH_SIZE, columns=FEATURES + ["Label"], use_threads=False
    ):
        batch_len = batch.num_rows
        end = processed + batch_len
        if end <= start_at:
            processed = end
            continue
        if processed != start_at:
            raise RuntimeError(f"Training resume offset is not on a batch boundary: {start_at}")
        frame = batch.select(FEATURES + ["Label"]).to_pandas()
        y = frame["Label"].to_numpy()
        if not np.all(y == 0):
            raise RuntimeError("Training split includes non-benign rows; expected all 769,553 benign records.")
        x = frame[FEATURES].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(x).all():
            raise RuntimeError("Non-finite feature values found in preprocessed training data.")
        if processed == 0:
            transformer.fit(x)
        transformed = transformer.transform(x)
        model.partial_fit(transformed)
        processed = end
        elapsed = accumulated + time.monotonic() - segment_start
        atomic_joblib(checkpoint_path, {
            "signature": sig,
            "next_row": processed,
            "elapsed_seconds": elapsed,
            "rff": transformer,
            "model": model,
        })
        start_at = processed
        if processed // 100000 != previous_checkpoint // 100000 or processed == train_rows:
            log(f"{label}: training {processed:,}/{train_rows:,}")
            previous_checkpoint = processed
        del frame, y, x, transformed
    if processed != train_rows:
        raise RuntimeError(f"Training row count mismatch: {processed:,} != {train_rows:,}")

    training_seconds = accumulated + time.monotonic() - segment_start
    package = {"rff": transformer, "model": model}
    atomic_joblib(model_path, package)
    atomic_json(completion_path, {
        "signature": sig,
        "training_records": processed,
        "all_training_records_benign": True,
        "training_seconds": training_seconds,
        "training_batch_size": TRAIN_BATCH_SIZE,
    })
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return transformer, model, training_seconds, processed


def score_split(split, path, nrows, gamma, transformer, model, folder, saved_package=None, saved_threshold=None):
    label = gamma_label(gamma)
    scores_path = folder / f"{split}_scores.npy"
    state_path = folder / f"{split}_checkpoint.json"
    score_signature = split_signature(path, nrows, gamma) + f":{split}:rff{RFF_COMPONENTS}:nu{NU}:b{SCORE_BATCH_SIZE}"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("signature") != score_signature:
            raise RuntimeError(f"Scoring checkpoint signature mismatch: {state_path}")
        resume_to = int(state["next_row"])
    else:
        resume_to = 0
    scores = open_memmap(scores_path, nrows, np.float64)
    segment_start = time.monotonic()
    processed = 0
    next_progress = ((resume_to // 1000000) + 1) * 1000000
    production_repro = None
    production_test_parity = None
    # Keep a separate reproducibility checkpoint so an interrupted reference
    # scoring pass cannot accidentally lose its saved-model comparison.
    repro_path = folder / "production_model_reproducibility.json"
    if gamma == PRODUCTION_GAMMA and repro_path.exists():
        production_repro = json.loads(repro_path.read_text())

    selected = FEATURES + ["Label"]
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=SCORE_BATCH_SIZE, columns=selected, use_threads=False
    ):
        end = processed + batch.num_rows
        if end <= resume_to:
            processed = end
            continue
        if processed != resume_to:
            raise RuntimeError(f"{split} resume offset is not on a batch boundary: {resume_to}")
        x = batch.select(FEATURES).to_pandas().to_numpy(dtype=np.float32, copy=False)
        y = batch.column(batch.schema.get_field_index("Label")).to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        if np.any((y != 0) & (y != 1)):
            raise RuntimeError(f"Unexpected labels found in {split} split.")
        rff_values = transformer.transform(x)
        current_scores = -np.asarray(model.decision_function(rff_values), dtype=np.float64).reshape(-1)
        scores[processed:end] = current_scores
        scores.flush()

        if gamma == PRODUCTION_GAMMA and split == "validation" and production_repro is None and saved_package is not None:
            saved_rff = saved_package["rff"]
            saved_model = saved_package["model"]
            saved_scores = -np.asarray(saved_model.decision_function(saved_rff.transform(x)), dtype=np.float64).reshape(-1)
            production_repro = {
                "comparison_split": "validation",
                "compared_rows": int(len(current_scores)),
                "saved_production_threshold": float(saved_threshold),
                "new_model_score_max_abs_difference": float(np.max(np.abs(current_scores - saved_scores))),
                "new_model_score_mean_abs_difference": float(np.mean(np.abs(current_scores - saved_scores))),
                "exact_score_matches": int(np.count_nonzero(current_scores == saved_scores)),
                "prediction_agreement_at_saved_threshold": float(np.mean((current_scores > saved_threshold) == (saved_scores > saved_threshold))),
            }
            atomic_json(repro_path, production_repro)

        processed = end
        atomic_json(state_path, {"signature": score_signature, "next_row": processed})
        resume_to = processed
        if processed >= next_progress or processed == nrows:
            log(f"{label}: {split} scoring {processed:,}/{nrows:,}")
            next_progress = ((processed // 1000000) + 1) * 1000000
        del x, y, rff_values, current_scores
    if processed != nrows:
        raise RuntimeError(f"{split} row count mismatch: {processed:,} != {nrows:,}")
    scores.flush()
    return scores, time.monotonic() - segment_start, production_repro


def calibrate_validation(scores, nrows, gamma, folder):
    calibration_path = folder / "validation_calibration.json"
    sig = split_signature(VALIDATION_FILE, nrows, gamma) + ":quantile0.99:greater-than"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text())
        if calibration.get("signature") != sig:
            raise RuntimeError(f"Calibration signature mismatch: {calibration_path}")
        return calibration
    benign_chunks = []
    benign_count = attack_count = pos = 0
    for batch in pq.ParquetFile(VALIDATION_FILE).iter_batches(
        batch_size=SCORE_BATCH_SIZE, columns=["Label"], use_threads=False
    ):
        y = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        end = pos + len(y)
        benign = y == 0
        benign_count += int(benign.sum())
        attack_count += int((y == 1).sum())
        benign_chunks.append(np.asarray(scores[pos:end][benign], dtype=np.float64))
        pos = end
    if pos != nrows or benign_count == 0:
        raise RuntimeError("Validation labels/benign count failed full-split verification.")
    benign_scores = np.concatenate(benign_chunks)
    threshold = float(np.quantile(benign_scores, 1.0 - TARGET_VALIDATION_FPR))
    observed_fpr = float(np.mean(benign_scores > threshold))
    calibration = {
        "signature": sig,
        "threshold": threshold,
        "target_validation_fpr": TARGET_VALIDATION_FPR,
        "validation_fpr": observed_fpr,
        "validation_records": nrows,
        "benign_validation_records": benign_count,
        "attack_validation_records": attack_count,
        "quantile_method": "numpy.quantile default (linear), 99th percentile of all benign validation scores",
        "prediction_rule": "anomaly score > threshold",
    }
    atomic_json(calibration_path, calibration)
    return calibration


def calculate_test_metrics(scores, gamma, threshold, folder):
    labels_path = folder / "test_labels.npy"
    state_path = folder / "test_labels_checkpoint.json"
    nrows = EXPECTED_ROWS["test"]
    sig = split_signature(TEST_FILE, nrows, gamma) + ":test-labels-v1"
    if state_path.exists():
        st = json.loads(state_path.read_text())
        if st.get("signature") != sig:
            raise RuntimeError("Test label checkpoint signature mismatch")
        resume_to = int(st["next_row"])
    else:
        resume_to = 0
    labels = open_memmap(labels_path, nrows, np.int8)
    processed = 0
    for batch in pq.ParquetFile(TEST_FILE).iter_batches(batch_size=SCORE_BATCH_SIZE, columns=["Label"], use_threads=False):
        end = processed + batch.num_rows
        if end <= resume_to:
            processed = end
            continue
        if processed != resume_to:
            raise RuntimeError("Test label checkpoint is not aligned to scoring batches")
        labels[processed:end] = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        labels.flush()
        processed = end
        atomic_json(state_path, {"signature": sig, "next_row": processed})
        resume_to = processed
    if processed != nrows:
        raise RuntimeError(f"Test labels mismatch: {processed:,} != {nrows:,}")

    y = np.asarray(labels)
    s = np.asarray(scores)
    pred = s > threshold
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    tn = int(np.count_nonzero((~pred) & (y == 0)))
    fn = int(np.count_nonzero((~pred) & (y == 1)))
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # scikit-learn computes the full-data ranking metrics from every test row.
    roc_auc = float(roc_auc_score(y, s))
    pr_auc = float(average_precision_score(y, s))
    metrics = {
        "test_records": n,
        "benign_test_records": int(np.count_nonzero(y == 0)),
        "attack_test_records": int(np.count_nonzero(y == 1)),
        "threshold": float(threshold),
        "prediction_rule": "anomaly score > threshold",
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "FPR": fp / (fp + tn) if fp + tn else 0.0,
        "ROC_AUC": roc_auc,
        "PR_AUC_average_precision": pr_auc,
    }
    pd.DataFrame([{"TN": tn, "FP": fp, "FN": fn, "TP": tp}]).to_csv(folder / "confusion_matrix.csv", index=False)
    del y, s, pred, labels
    gc.collect()
    return metrics


def main():
    if OUT.exists() and not (OUT / "run_configuration.json").exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Unrecognized existing output folder; refusing to mix or overwrite: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = check_dataset()
    saved_package, tuning_cfg, final_cfg, production_metrics, checks, saved_model_settings = validate_saved_production()

    if not (OUT / "run_configuration.json").exists():
        config = {
            "experiment": "Experiment B OCSVM Gamma Sensitivity Analysis",
            "algorithm": "Approximate RFF + SGD One-Class SVM (not exact conventional kernel OCSVM)",
            "production_reference": {
                "RFF_components": RFF_COMPONENTS,
                "gamma": PRODUCTION_GAMMA,
                "gamma_fraction": "1/39",
                "nu": NU,
                "random_seed": RANDOM_STATE,
                "training_batch_size": TRAIN_BATCH_SIZE,
                "scoring_batch_size": SCORE_BATCH_SIZE,
                "saved_model_checks": checks,
                "saved_SGD_settings": saved_model_settings,
            },
            "gamma_grid": [
                {"gamma": g, "multiplier_from_production": m, "label": gamma_label(g), "is_production_reference": bool(g == PRODUCTION_GAMMA)}
                for g, m in zip(GAMMAS, GAMMA_MULTIPLIERS)
            ],
            "grid_rationale": "Five log-spaced values at factors 1/4, 1/2, 1, 2, and 4 around production gamma. The symmetric factor-of-two steps probe both smoother and more localized RBF similarities while changing gamma alone.",
            "fixed_settings": {
                "feature_count": len(FEATURES), "feature_order": FEATURES,
                "RFF_components": RFF_COMPONENTS, "nu": NU, "random_seed": RANDOM_STATE,
                "training_batch_size": TRAIN_BATCH_SIZE, "scoring_batch_size": SCORE_BATCH_SIZE,
                "training_order": "existing train.parquet order", "training_method": "partial_fit per batch; all benign rows",
                "model_settings": saved_model_settings,
                "threshold_calibration": "99th percentile of all benign validation anomaly scores using numpy.quantile; prediction score > threshold",
                "sampling": False, "retraining_split": False,
            },
            "split_rows": rows,
            "saved_production_threshold": float(final_cfg["Threshold"]),
            "saved_production_test_metrics": production_metrics,
            "output_directory": str(OUT),
            "checkpointing": "atomic per-training-batch model checkpoints and per-scoring-batch score/label memmap offsets",
        }
        atomic_json(OUT / "run_configuration.json", config)
    else:
        config = json.loads((OUT / "run_configuration.json").read_text())
        if [float(x["gamma"]) for x in config["gamma_grid"]] != list(GAMMAS):
            raise RuntimeError("Existing output configuration has a different gamma grid.")
        if config["split_rows"] != rows:
            raise RuntimeError("Existing output configuration has different split sizes.")

    summary_rows = []
    run_start = time.monotonic()
    for gamma in GAMMAS:
        label = gamma_label(gamma)
        folder = OUT / label
        folder.mkdir(parents=True, exist_ok=True)
        configuration = {
            "algorithm": "Approximate RBFSampler + SGDOneClassSVM (not exact conventional kernel OCSVM)",
            "gamma": gamma,
            "gamma_multiplier_from_production": gamma / PRODUCTION_GAMMA,
            "production_gamma": PRODUCTION_GAMMA,
            "RFF_components": RFF_COMPONENTS,
            "nu": NU,
            "random_seed": RANDOM_STATE,
            "training_batch_size": TRAIN_BATCH_SIZE,
            "scoring_batch_size": SCORE_BATCH_SIZE,
            "training_order": "train.parquet row order",
            "training_method": "incremental partial_fit on all benign training records",
            "SGDOneClassSVM_settings": saved_model_settings,
            "validation_threshold": "numpy.quantile of all benign validation anomaly scores at 0.99",
            "prediction_rule": "anomaly score > threshold",
            "target_validation_fpr": TARGET_VALIDATION_FPR,
            "split_rows": rows,
            "sampling": False,
        }
        per_gamma_config_path = folder / "configuration.json"
        if per_gamma_config_path.exists():
            if json.loads(per_gamma_config_path.read_text()) != configuration:
                raise RuntimeError(f"Existing per-gamma configuration differs for {label}")
        else:
            atomic_json(per_gamma_config_path, configuration)
        result_path = folder / "results.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result.get("gamma") != gamma or result.get("test_records") != rows["test"]:
                raise RuntimeError(f"Existing result is incomplete or mismatched for {label}")
            summary_rows.append(result)
            log(f"{label}: already complete; reusing verified saved result")
            continue

        config_start = time.monotonic()
        log(f"Starting {label} (gamma={gamma:.12g})")
        train_start = time.monotonic()
        transformer, model, training_seconds, trained_rows = train_gamma(gamma, folder, rows["train"])
        if trained_rows != rows["train"]:
            raise RuntimeError(f"Training incomplete for {label}")
        training_call_seconds = time.monotonic() - train_start

        validation_start = time.monotonic()
        val_scores, validation_scoring_seconds, production_repro = score_split(
            "validation", VALIDATION_FILE, rows["validation"], gamma,
            transformer, model, folder,
            saved_package=saved_package,
            saved_threshold=float(final_cfg["Threshold"]),
        )
        calibration = calibrate_validation(val_scores, rows["validation"], gamma, folder)
        validation_wall_seconds = time.monotonic() - validation_start
        log(f"{label}: threshold={calibration['threshold']:.12g}; validation FPR={calibration['validation_fpr']:.8f}")

        test_start = time.monotonic()
        test_scores, test_scoring_seconds, _ = score_split(
            "test", TEST_FILE, rows["test"], gamma, transformer, model, folder
        )
        metrics = calculate_test_metrics(test_scores, gamma, calibration["threshold"], folder)
        test_wall_seconds = time.monotonic() - test_start

        result = {
            "algorithm": "Approximate RBFSampler + SGDOneClassSVM",
            "gamma": gamma,
            "gamma_multiplier_from_production": gamma / PRODUCTION_GAMMA,
            "RFF_components": RFF_COMPONENTS,
            "nu": NU,
            "random_seed": RANDOM_STATE,
            "training_records": trained_rows,
            "validation_records": rows["validation"],
            "test_records": rows["test"],
            "threshold": calibration["threshold"],
            "target_validation_fpr": TARGET_VALIDATION_FPR,
            "validation_fpr": calibration["validation_fpr"],
            "validation_benign_records": calibration["benign_validation_records"],
            "test_metrics": metrics,
            "training_elapsed_seconds": training_seconds,
            "training_stage_wall_seconds_this_invocation": training_call_seconds,
            "validation_scoring_seconds": validation_scoring_seconds,
            "validation_stage_wall_seconds": validation_wall_seconds,
            "test_scoring_seconds": test_scoring_seconds,
            "test_stage_wall_seconds_including_auc": test_wall_seconds,
            "configuration_elapsed_seconds": time.monotonic() - config_start,
            "production_model_reproducibility_check": production_repro if gamma == PRODUCTION_GAMMA else None,
            "completed": True,
        }
        atomic_json(result_path, result)
        summary_rows.append(result)
        log(f"Completed {label}: test recall={metrics['recall']:.8f}, F1={metrics['f1']:.8f}, ROC-AUC={metrics['ROC_AUC']:.8f}, PR-AUC={metrics['PR_AUC_average_precision']:.8f}")
        del transformer, model, val_scores, test_scores
        gc.collect()

    # Re-read results so an interrupted invocation can consolidate all finished
    # configurations without trusting its in-memory progress.
    complete_results = []
    failures = []
    for gamma in GAMMAS:
        p = OUT / gamma_label(gamma) / "results.json"
        if p.exists():
            r = json.loads(p.read_text())
            if r.get("completed") and r.get("test_records") == rows["test"]:
                complete_results.append(r)
            else:
                failures.append({"gamma": gamma, "status": "incomplete result artifact"})
        else:
            failures.append({"gamma": gamma, "status": "incomplete or failed; resume with the same command"})
    fields = ["gamma", "gamma_multiplier_from_production", "threshold", "validation_fpr", "test_fpr", "accuracy", "precision", "recall", "f1", "ROC_AUC", "PR_AUC_average_precision", "TN", "FP", "FN", "TP", "training_elapsed_seconds", "validation_scoring_seconds", "test_scoring_seconds", "configuration_elapsed_seconds"]
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in complete_results:
            m = r["test_metrics"]
            w.writerow({
                "gamma": r["gamma"], "gamma_multiplier_from_production": r["gamma_multiplier_from_production"],
                "threshold": r["threshold"], "validation_fpr": r["validation_fpr"],
                "test_fpr": m["FPR"], "accuracy": m["accuracy"], "precision": m["precision"],
                "recall": m["recall"], "f1": m["f1"], "ROC_AUC": m["ROC_AUC"],
                "PR_AUC_average_precision": m["PR_AUC_average_precision"],
                "TN": m["TN"], "FP": m["FP"], "FN": m["FN"], "TP": m["TP"],
                "training_elapsed_seconds": r["training_elapsed_seconds"],
                "validation_scoring_seconds": r["validation_scoring_seconds"],
                "test_scoring_seconds": r["test_scoring_seconds"],
                "configuration_elapsed_seconds": r["configuration_elapsed_seconds"],
            })
    atomic_json(OUT / "summary.json", {
        "completed_configurations": len(complete_results),
        "total_configurations": len(GAMMAS),
        "all_configurations_complete": len(complete_results) == len(GAMMAS),
        "failed_or_incomplete_configurations": failures,
        "invocation_elapsed_seconds": time.monotonic() - run_start,
        "results": complete_results,
    })
    log(f"Run status: {len(complete_results)}/{len(GAMMAS)} configurations complete")
    if failures:
        log(f"Failed/incomplete configurations: {failures}")


if __name__ == "__main__":
    main()
