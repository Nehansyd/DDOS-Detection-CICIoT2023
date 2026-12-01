"""Checkpointed full-data LOF robustness experiment for Experiment B.

Run from the project directory with:
    python3 scripts/experiment_B_lof_full_feature_robustness_v1.py

Uses the saved 39-feature HNSW index and fixed parquet split. It does not train
or overwrite production artifacts. HNSW query results follow the documented
labels, squared-L2 distances return order. Training queries request K+1 and
remove the row's own ID; validation/test queries request exactly K.
"""
import csv
import hashlib
import json
import time
from pathlib import Path

import hnswlib
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/experiment_B/processed"
BASE = ROOT / "results/experiment_B"
OUT = BASE / "lof_full_feature_robustness_v1"
INDEX_FILE = BASE / "lof_baseline/lof_hnsw_index.bin"
PROD_KDIST = BASE / "lof_tuning/best_k_distance.npy"
PROD_LRD = BASE / "lof_tuning/best_training_lrd.npy"
PROD_TEST = BASE / "lof_final_test/test_scores.npy"
PROD_METRICS = BASE / "lof_final_test/lof_final_metrics.json"
PROD_TUNING = BASE / "lof_tuning/best_lof_configuration.json"
FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
    "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
]
THREADS = 2
BATCH = 20000
TARGET_FPR = 0.01
EPS = 1e-12
GRID = [(10, 100), (20, 50), (20, 100), (20, 200), (40, 100)]
EXPECTED = {"train": 769553, "validation": 23001190, "test": 23005957}


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def load_state(path, signature):
    if not path.exists():
        return {"signature": signature, "next_row": 0}
    state = json.loads(path.read_text())
    if state.get("signature") != signature:
        raise RuntimeError(f"Checkpoint signature mismatch: {path}")
    return state


def save_state(path, signature, next_row, **extra):
    atomic_json(path, {"signature": signature, "next_row": next_row, **extra})


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def rows(path):
    return pq.ParquetFile(path).metadata.num_rows


def open_index(ef):
    idx = hnswlib.Index(space="l2", dim=len(FEATURES))
    idx.load_index(str(INDEX_FILE))
    idx.set_num_threads(THREADS)
    idx.set_ef(ef)
    return idx


def make_npy(path, shape, dtype):
    if path.exists():
        arr = np.load(path, mmap_mode="r+")
        if arr.shape != shape or arr.dtype != np.dtype(dtype):
            raise RuntimeError(f"Checkpoint array shape/dtype mismatch: {path}")
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def train_density(index, k, ef, folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    kd_path, lrd_path = folder / "training_k_distance.npy", folder / "training_lrd.npy"
    state_path = folder / "training_checkpoint.json"
    sig = f"train:v1:k{k}:ef{ef}:n{n}:index{hash_file(INDEX_FILE)}"
    st = load_state(state_path, sig)
    kd = make_npy(kd_path, (n,), np.float32)
    lrd = make_npy(lrd_path, (n,), np.float32)
    pos = int(st["next_row"])
    pf = pq.ParquetFile(DATA / "train.parquet")
    for batch in pf.iter_batches(batch_size=BATCH, columns=FEATURES, use_threads=False):
        if pos >= n:
            break
        end = pos + batch.num_rows
        if end <= st["next_row"]:
            pos = end
            continue
        if pos != st["next_row"]:
            raise RuntimeError("Training checkpoint is not aligned to parquet batches")
        x = batch.to_pandas().to_numpy(dtype=np.float32, copy=False)
        if len(x) > n - pos:
            x = x[:n - pos]
            end = n
        ids, d2 = index.knn_query(x, k=k + 1, num_threads=THREADS)
        dist = np.sqrt(np.maximum(d2, 0)).astype(np.float32, copy=False)
        sel_ids = np.empty((len(x), k), dtype=np.int32)
        sel_dist = np.empty((len(x), k), dtype=np.float32)
        row_ids = np.arange(pos, end, dtype=np.int32)
        for i in range(len(x)):
            keep = ids[i] != row_ids[i]
            chosen = np.flatnonzero(keep)[:k]
            if len(chosen) != k:
                raise RuntimeError(f"Could not select K={k} non-self training neighbors at row {pos+i}")
            sel_ids[i], sel_dist[i] = ids[i, chosen], dist[i, chosen]
        kd[pos:end] = sel_dist.max(axis=1)
        reach = np.maximum(sel_dist, kd[sel_ids])
        lrd[pos:end] = (1.0 / np.maximum(reach.mean(axis=1), EPS)).astype(np.float32)
        kd.flush(); lrd.flush()
        pos = end
        st["next_row"] = pos
        save_state(state_path, sig, pos)
        print(f"K={k} ef={ef} training density: {pos:,}/{n:,}", flush=True)
    if pos != n:
        raise RuntimeError(f"Training rows mismatch: processed {pos}, expected {n}")
    return kd, lrd


def score_batches(index, kd, lrd, x, k):
    ids, d2 = index.knn_query(x, k=k, num_threads=THREADS)
    dist = np.sqrt(np.maximum(d2, 0)).astype(np.float32, copy=False)
    # Keep same additive epsilon convention as the saved full-feature final test.
    reach = np.maximum(dist, np.asarray(kd[ids], dtype=np.float32))
    query_lrd = 1.0 / (reach.mean(axis=1, dtype=np.float64) + EPS)
    return (np.asarray(lrd[ids], dtype=np.float64).mean(axis=1) / query_lrd).astype(np.float32)


def score_split(index, kd, lrd, k, ef, split, n):
    path = DATA / f"{split}.parquet"
    scores_path = OUT / f"k{k}_ef{ef}_{split}_scores.npy"
    state_path = OUT / f"k{k}_ef{ef}_{split}_checkpoint.json"
    sig = f"score:v1:{split}:k{k}:ef{ef}:n{n}:index{hash_file(INDEX_FILE)}"
    st = load_state(state_path, sig)
    scores = make_npy(scores_path, (n,), np.float32)
    pos = int(st["next_row"])
    columns = FEATURES + (["Label"] if split == "validation" else [])
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=columns, use_threads=False):
        end = pos + batch.num_rows
        if end <= st["next_row"]:
            pos = end
            continue
        if pos != st["next_row"]:
            raise RuntimeError(f"{split} checkpoint is not aligned to parquet batches")
        x = batch.select(FEATURES).to_pandas().to_numpy(dtype=np.float32, copy=False)
        scores[pos:end] = score_batches(index, kd, lrd, x, k)
        scores.flush()
        pos = end
        st["next_row"] = pos
        save_state(state_path, sig, pos)
        print(f"K={k} ef={ef} {split}: {pos:,}/{n:,}", flush=True)
    if pos != n:
        raise RuntimeError(f"{split} rows mismatch: processed {pos}, expected {n}")
    return scores


def calibration(scores):
    benign = []
    pos = 0
    for batch in pq.ParquetFile(DATA / "validation.parquet").iter_batches(batch_size=BATCH, columns=["Label"], use_threads=False):
        labels = batch.column(0).to_numpy(zero_copy_only=False)
        benign.append(np.asarray(scores[pos:pos+len(labels)][labels == 0], dtype=np.float32))
        pos += len(labels)
    vals = np.concatenate(benign)
    threshold = float(np.quantile(vals, 1.0 - TARGET_FPR))
    return threshold, int(len(vals)), float(np.mean(vals >= threshold))


def metrics(test_scores, threshold, k, ef):
    tp = fp = tn = fn = 0
    category_counts = {}
    pos = 0
    for batch in pq.ParquetFile(DATA / "test.parquet").iter_batches(batch_size=BATCH, columns=["Label", "Attack_Category"], use_threads=False):
        labels = batch.column(0).to_numpy(zero_copy_only=False).astype(bool)
        cats = batch.column(1).to_pylist()
        s = np.asarray(test_scores[pos:pos+len(labels)])
        pred = s >= threshold
        tp += int(np.count_nonzero(pred & labels)); fp += int(np.count_nonzero(pred & ~labels))
        tn += int(np.count_nonzero(~pred & ~labels)); fn += int(np.count_nonzero(~pred & labels))
        for cat in set(cats):
            if cat in (None, "", "nan", "None"): continue
            ix = np.fromiter((v == cat for v in cats), dtype=bool, count=len(cats)) & labels
            if ix.any():
                z = category_counts.setdefault(str(cat), [0, 0])
                z[0] += int(ix.sum()); z[1] += int(np.count_nonzero(pred & ix))
        pos += len(labels)
    total = tp+fp+tn+fn
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"K":k,"ef_search":ef,"Test_Records":total,"Threshold":threshold,
        "TN":tn,"FP":fp,"FN":fn,"TP":tp,"Accuracy":(tp+tn)/total,
        "Precision":precision,"Recall":recall,"F1_Score":f1,
        "Test_FPR":fp/(fp+tn) if fp+tn else 0.0,
        "category_recall":{c:{"attacks":v[0],"detected":v[1],"recall":v[1]/v[0]} for c,v in sorted(category_counts.items())}}


def main():
    if OUT.exists() and not (OUT / "run_configuration.json").exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Unrecognized existing output; refusing to use: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (INDEX_FILE, PROD_KDIST, PROD_LRD, PROD_TEST, PROD_METRICS, PROD_TUNING):
        if not p.exists(): raise FileNotFoundError(p)
    counts = {s:rows(DATA/f"{s}.parquet") for s in EXPECTED}
    if counts != EXPECTED: raise RuntimeError(f"Split row counts differ from audit: {counts}")
    cfg_path = OUT / "run_configuration.json"
    config = {"experiment":"B", "scope":"39-feature LOF robustness",
        "features":FEATURES,"grid":[{"K":k,"ef_search":ef} for k,ef in GRID],
        "training_search":"HNSW knn_query(K+1), standard labels/distances assignment; remove self by row ID, retain first K; sqrt squared-L2 distances",
        "validation_test_search":"HNSW knn_query(K), standard labels/distances assignment; sqrt squared-L2 distances",
        "calibration":"99th percentile of all benign validation LOF scores, prediction uses score >= threshold",
        "target_validation_fpr":TARGET_FPR,"threads":THREADS,"batch_size":BATCH,
        "epsilon":EPS,"split_rows":counts,"sampling":False,"retraining":False,
        "index":str(INDEX_FILE),"output_directory":str(OUT),"checkpointing":"Per parquet batch; resumable by row offset",
        "production_reference":"K=20, ef_search=100; production outputs remain untouched and are compared after recomputation"}
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
        raise RuntimeError("Existing run configuration differs; refusing to mix results")
    atomic_json(cfg_path, config)
    ntrain, nval, ntest = counts["train"], counts["validation"], counts["test"]
    index = None
    current_ef = None
    results = []
    run_start = time.monotonic()
    for k, ef in GRID:
        t0 = time.monotonic()
        print(f"\nStarting K={k}, ef_search={ef}", flush=True)
        if index is None or current_ef != ef:
            index = open_index(ef)
            current_ef = ef
        if k == 20 and ef == 100:
            kd = np.load(PROD_KDIST, mmap_mode="r")
            lrd = np.load(PROD_LRD, mmap_mode="r")
            density_seconds = 0.0
            density_source = "saved production training k-distance and LRD"
        else:
            td = time.monotonic()
            kd, lrd = train_density(index, k, ef, OUT / f"k{k}_ef{ef}", ntrain)
            density_seconds = time.monotonic()-td
            density_source = "recomputed from saved HNSW index"
        tv = time.monotonic(); val_scores = score_split(index,kd,lrd,k,ef,"validation",nval)
        threshold, benign_n, val_fpr = calibration(val_scores); validation_seconds=time.monotonic()-tv
        tt = time.monotonic(); test_scores = score_split(index,kd,lrd,k,ef,"test",ntest)
        result = metrics(test_scores,threshold,k,ef); test_seconds=time.monotonic()-tt
        result.update({"Validation_Records":nval,"Validation_Benign_Records":benign_n,
            "Target_Validation_FPR":TARGET_FPR,"Validation_FPR":val_fpr,
            "Training_Density_Seconds":density_seconds,"Validation_Seconds":validation_seconds,
            "Test_Seconds_including_metrics":test_seconds,"Total_Configuration_Seconds":time.monotonic()-t0,
            "Training_Density_Source":density_source})
        if k == 20 and ef == 100:
            prod = json.loads(PROD_METRICS.read_text())
            saved = np.load(PROD_TEST,mmap_mode="r")
            equal = 0; max_abs = 0.0; changed_at_saved_threshold = 0; changed_with_recalibrated_threshold = 0
            for start in range(0,ntest,BATCH):
                end=min(start+BATCH,ntest)
                a=np.asarray(test_scores[start:end]); b=np.asarray(saved[start:end])
                equal += int(np.count_nonzero(a==b)); max_abs=max(max_abs,float(np.max(np.abs(a-b))))
                saved_threshold=float(prod["Threshold"])
                changed_at_saved_threshold += int(np.count_nonzero((a >= saved_threshold) != (b >= saved_threshold)))
                changed_with_recalibrated_threshold += int(np.count_nonzero((a >= threshold) != (b >= saved_threshold)))
            result["production_parity"]={"saved_threshold":prod["Threshold"],
                "saved_test_confusion":{"TN":prod["TN"],"FP":prod["FP"],"FN":prod["FN"],"TP":prod["TP"]},
                "recomputed_scores_exactly_equal_count":equal,"test_rows":ntest,
                "test_score_max_abs_difference":max_abs,
                "prediction_flips_at_saved_threshold":changed_at_saved_threshold,
                "prediction_flips_using_recalibrated_threshold_vs_saved_predictions":changed_with_recalibrated_threshold,
                "confusion_matches_saved":all(result[x]==prod[x] for x in ("TN","FP","FN","TP")),
                "recomputed_threshold_difference":threshold-float(prod["Threshold"])}
        atomic_json(OUT / f"k{k}_ef{ef}_results.json",result)
        results.append(result)
        print(f"Finished K={k}, ef={ef}: threshold={threshold:.10g}, validation FPR={val_fpr:.8f}, test recall={result['Recall']:.8f}, F1={result['F1_Score']:.8f}",flush=True)
    # Collect all completed configurations, including those from an earlier resumed invocation.
    all_results=[]
    for k,ef in GRID:
        p=OUT/f"k{k}_ef{ef}_results.json"
        if p.exists(): all_results.append(json.loads(p.read_text()))
    fields=["K","ef_search","Threshold","Validation_FPR","Test_FPR","Accuracy","Precision","Recall","F1_Score","TN","FP","FN","TP","Training_Density_Seconds","Validation_Seconds","Test_Seconds_including_metrics","Total_Configuration_Seconds"]
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({x:r.get(x) for x in fields} for r in all_results)
    atomic_json(OUT/"summary.json",{"completed_configurations":len(all_results),"grid_size":len(GRID),
        "all_configurations_complete":len(all_results)==len(GRID),"run_elapsed_seconds":time.monotonic()-run_start,
        "results":all_results})
    print(f"\nCompleted configurations: {len(all_results)}/{len(GRID)}; elapsed seconds this invocation: {time.monotonic()-run_start:.1f}",flush=True)


if __name__ == "__main__":
    main()
