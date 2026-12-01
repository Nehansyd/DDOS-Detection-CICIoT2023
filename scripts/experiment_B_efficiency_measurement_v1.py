"""Checkpointed full-split scoring/RSS measurements for Experiment B.

Run one fresh process per model/split, e.g.:
  python3 scripts/experiment_B_efficiency_measurement_v1.py isolation_forest validation
The output lives in a new versioned directory and never changes production files.
"""
import argparse, json, os, resource, time
from pathlib import Path

import joblib
import hnswlib
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/experiment_B/processed"
OUT = ROOT / "results/experiment_B/efficiency_assessment_v1"
FEATURES = ["Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance"]
ROWS = {"validation": 23001190, "test": 23005957}
BATCH = 20000

def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["isolation_forest", "lof", "ocsvm"])
    ap.add_argument("split", choices=["validation", "test"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    key = f"{a.model}_{a.split}"
    data_path = DATA / f"{a.split}.parquet"
    n = ROWS[a.split]
    score_path, state_path = OUT/f"{key}_scores.npy", OUT/f"{key}_checkpoint.json"
    signature = {"model":a.model,"split":a.split,"rows":n,"batch":BATCH,"features":FEATURES}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("signature") != signature:
            raise RuntimeError("Checkpoint signature mismatch")
    else:
        state = {"signature":signature,"next_row":0,"scoring_seconds":0.0,"setup_seconds":None}
    arr = (np.load(score_path,mmap_mode="r+") if score_path.exists() else
           np.lib.format.open_memmap(score_path,mode="w+",dtype=np.float32,shape=(n,)))
    if arr.shape != (n,): raise RuntimeError("Checkpoint score array has wrong size")
    t_setup=time.perf_counter()
    if a.model == "isolation_forest":
        model=joblib.load(ROOT/"results/experiment_B/isolation_forest_tuning/best_isolation_forest_model.joblib")
        scorer=lambda x: -model.score_samples(x)
    elif a.model == "ocsvm":
        from sklearn.kernel_approximation import RBFSampler
        package=joblib.load(ROOT/"results/experiment_B/ocsvm_gamma_sensitivity_v1/gamma_0p025641025641/trained_model.joblib")
        rff, model=package["rff"],package["model"]
        scorer=lambda x: -np.asarray(model.decision_function(rff.transform(x))).reshape(-1)
    else:
        index=hnswlib.Index(space="l2",dim=len(FEATURES))
        index.load_index(str(ROOT/"results/experiment_B/lof_baseline/lof_hnsw_index.bin"))
        index.set_num_threads(2); index.set_ef(100)
        kd=np.load(ROOT/"results/experiment_B/lof_tuning/best_k_distance.npy",mmap_mode="r")
        lrd=np.load(ROOT/"results/experiment_B/lof_tuning/best_training_lrd.npy",mmap_mode="r")
        def scorer(x):
            ids,d2=index.knn_query(x,k=20,num_threads=2)
            d=np.sqrt(np.maximum(d2,0)).astype(np.float32,copy=False)
            reach=np.maximum(d,np.asarray(kd[ids],dtype=np.float32))
            qlrd=1.0/(reach.mean(axis=1,dtype=np.float64)+1e-12)
            return (np.asarray(lrd[ids],dtype=np.float64).mean(axis=1)/qlrd).astype(np.float32)
    if state["setup_seconds"] is None:
        state["setup_seconds"]=time.perf_counter()-t_setup
    pos=int(state["next_row"]); accumulated=float(state["scoring_seconds"])
    parquet=pq.ParquetFile(data_path); batch_start=pos
    for batch in parquet.iter_batches(batch_size=BATCH,columns=FEATURES,use_threads=False):
        end=batch_start+batch.num_rows
        if end<=pos:
            batch_start=end; continue
        if batch_start!=pos: raise RuntimeError("Checkpoint does not align to parquet batches")
        x=batch.to_pandas().to_numpy(dtype=np.float32,copy=False)
        tick=time.perf_counter(); scores=scorer(x); accumulated += time.perf_counter()-tick
        arr[pos:end]=scores; arr.flush(); pos=end; batch_start=end
        state.update(next_row=pos,scoring_seconds=accumulated)
        atomic_json(state_path,state)
        print(f"{key}: {pos:,}/{n:,}",flush=True)
    if pos!=n: raise RuntimeError(f"Processed {pos:,}, expected {n:,}")
    # macOS ru_maxrss is bytes; record raw process high-water RSS, not an estimate.
    peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result={**signature,"status":"complete","batch_size":BATCH,"setup_seconds":state["setup_seconds"],
            "scoring_seconds":accumulated,"throughput_records_per_second":n/accumulated,
            "process_peak_rss_bytes_measured":peak,"peak_rss_method":"getrusage(RUSAGE_SELF).ru_maxrss; macOS bytes",
            "score_output":str(score_path)}
    atomic_json(OUT/f"{key}_measurement.json",result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
