
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import hnswlib

PROJECT = Path(__file__).resolve().parent.parent
BASE = PROJECT / "results/experiment_B"

TEST = PROJECT / "dataset/experiment_B/processed/test.parquet"
INDEX_PATH = BASE / "lof_baseline/lof_hnsw_index.bin"
KD_PATH = BASE / "lof_tuning/best_k_distance.npy"
LRD_PATH = BASE / "lof_tuning/best_training_lrd.npy"
SCORES_PATH = BASE / "lof_final_test/test_lof_scores.parquet"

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

N = 10000
K = 20
EPSILON = 1e-12

print("=" * 70)
print("APPROXIMATE LOF SCORE DIFFERENCE DIAGNOSTIC")
print("=" * 70)

# Load first 10,000 test records.
print("\nLoading test features...")
table = pq.read_table(
    TEST,
    columns=FEATURES
).slice(0, N)

X = table.to_pandas().to_numpy(dtype=np.float32)

# Load HNSW index and training statistics.
print("Loading HNSW index...")
index = hnswlib.Index(space="l2", dim=len(FEATURES))
index.load_index(str(INDEX_PATH))
index.set_ef(100)
index.set_num_threads(2)

kd = np.load(KD_PATH)
lrd = np.load(LRD_PATH)

# Calculate LOF scores.
print("Calculating LOF scores...")
ids, squared_distances = index.knn_query(X, k=K)

distances = np.sqrt(np.maximum(squared_distances, 0))
reachability = np.maximum(distances, kd[ids])

query_lrd = 1.0 / (
    np.mean(reachability, axis=1) + EPSILON
)

calculated = (
    np.mean(lrd[ids], axis=1) / query_lrd
).astype(np.float64)

# Load saved scores in the same row order.
print("Loading saved LOF scores...")
saved = pq.read_table(
    SCORES_PATH,
    columns=["LOF_Score"]
).slice(0, N)["LOF_Score"].to_numpy()

saved = np.asarray(saved, dtype=np.float64)

# Differences.
absolute = np.abs(calculated - saved)

denominator = np.maximum(
    np.abs(saved),
    1e-12
)

relative = absolute / denominator

print("\nSCORE DISTRIBUTION")
print("-" * 70)

for name, values in [
    ("Calculated", calculated),
    ("Saved", saved),
    ("Absolute difference", absolute),
    ("Relative difference", relative),
]:
    print(f"\n{name}")
    print(
        pd.Series(values).describe(
            percentiles=[0.50, 0.90, 0.95, 0.99, 0.999]
        ).to_string()
    )

print("\nCOMPARISON")
print("-" * 70)
print("Maximum absolute difference:", absolute.max())
print("Mean absolute difference:", absolute.mean())
print("Maximum relative difference:", relative.max())
print("Mean relative difference:", relative.mean())
print("Rows with absolute difference > 0.01:", (absolute > 0.01).sum())
print("Rows with relative difference > 0.00001:", (relative > 0.00001).sum())

# Show the 10 rows with the largest absolute differences.
worst = np.argsort(absolute)[-10:][::-1]

print("\n10 LARGEST SCORE DIFFERENCES")
print("-" * 70)

report = pd.DataFrame({
    "Row": worst,
    "Calculated_Score": calculated[worst],
    "Saved_Score": saved[worst],
    "Absolute_Difference": absolute[worst],
    "Relative_Difference": relative[worst],
})

print(report.to_string(index=False))

print("\n" + "=" * 70)
print("LOF DIAGNOSTIC COMPLETED")
print("=" * 70)

