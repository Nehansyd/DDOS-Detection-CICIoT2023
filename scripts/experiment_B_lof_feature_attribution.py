
import json
from pathlib import Path

import hnswlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path.cwd()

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

K = 20
EF_SEARCH = 100
BATCH_SIZE = 20000

INDEX_PATH = ROOT / "results/experiment_B/lof_baseline/lof_hnsw_index.bin"
K_DISTANCE_PATH = ROOT / "results/experiment_B/lof_tuning/best_k_distance.npy"
TRAINING_LRD_PATH = ROOT / "results/experiment_B/lof_tuning/best_training_lrd.npy"
VALIDATION_PATH = ROOT / "dataset/experiment_B/processed/validation.parquet"

OUTPUT_DIR = ROOT / "results/experiment_B/lof_feature_attribution_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD MODEL COMPONENTS
# ============================================================

print("=" * 65)
print("EXPERIMENT B - LOF FEATURE ATTRIBUTION")
print("=" * 65)

index = hnswlib.Index(space="l2", dim=len(FEATURES))
index.load_index(str(INDEX_PATH))
index.set_ef(EF_SEARCH)

training_k_distance = np.load(K_DISTANCE_PATH).astype(np.float32)
training_lrd = np.load(TRAINING_LRD_PATH).astype(np.float32)

indexed_records = index.get_current_count()

if len(training_k_distance) != indexed_records:
    raise ValueError("Training k-distance array does not match index.")

if len(training_lrd) != indexed_records:
    raise ValueError("Training LRD array does not match index.")

if not np.isfinite(training_k_distance).all():
    raise ValueError("Non-finite training k-distance values.")

if not np.isfinite(training_lrd).all():
    raise ValueError("Non-finite training LRD values.")

print("HNSW index loaded:", f"{indexed_records:,}")
print("Training arrays verified.")


# ============================================================
# VALIDATION DATA
# ============================================================

parquet_file = pq.ParquetFile(VALIDATION_PATH)

required_columns = FEATURES + ["Attack_Category", "Label"]

missing = set(required_columns) - set(parquet_file.schema.names)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

total_records = parquet_file.metadata.num_rows

print("Validation records:", f"{total_records:,}")
print("Features:", len(FEATURES))
print("Neighbours:", K)
print("Batch size:", f"{BATCH_SIZE:,}")


# ============================================================
# AGGREGATION
# ============================================================

overall_sum = np.zeros(len(FEATURES), dtype=np.float64)
overall_count = 0

category_sums = {}
category_counts = {}
category_score_sums = {}
category_baseline_sums = {}

processed = 0
benign_processed = 0
attack_processed = 0

max_reconstruction_error = 0.0
max_relative_error = 0.0


# ============================================================
# PROCESS ALL VALIDATION RECORDS
# ============================================================

for batch_number, batch in enumerate(
    parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_columns
    ),
    start=1
):
    df = batch.to_pandas()

    X = df[FEATURES].to_numpy(dtype=np.float32)
    categories = df["Attack_Category"].astype(str).to_numpy()
    labels = df["Label"].to_numpy()

    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite input in batch {batch_number}.")

    neighbour_ids, squared_distances = index.knn_query(
        X,
        k=K,
        num_threads=2
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0.0)
    ).astype(np.float32)

    neighbour_k = training_k_distance[neighbour_ids]
    neighbour_lrd = training_lrd[neighbour_ids]

    reachability = np.maximum(distances, neighbour_k)

    mean_neighbour_lrd = np.mean(neighbour_lrd, axis=1)

    # Reproduce the LOF scoring formula.
    lof_scores = (
        mean_neighbour_lrd *
        np.mean(reachability, axis=1)
    )

    # Distance above the neighbour's training k-distance floor.
    excess_distance = np.maximum(
        distances - neighbour_k,
        0.0
    )

    contributions = np.zeros(
        (len(X), K, len(FEATURES)),
        dtype=np.float32
    )

    for neighbour_position in range(K):

        ids = neighbour_ids[:, neighbour_position]

        neighbour_vectors = np.asarray(
            index.get_items(ids),
            dtype=np.float32
        )

        differences = X - neighbour_vectors
        squared_differences = differences ** 2

        squared_total = np.sum(
            squared_differences,
            axis=1
        )

        excess = excess_distance[:, neighbour_position]

        valid = squared_total > 0

        weights = np.zeros_like(squared_differences)

        weights[valid] = (
            squared_differences[valid] /
            squared_total[valid, None]
        )

        contributions[:, neighbour_position, :] = (
            weights * excess[:, None]
        )

    # Average contributions over neighbours and multiply by
    # the mean neighbour local reachability density.
    row_contributions = (
        np.mean(contributions, axis=1) *
        mean_neighbour_lrd[:, None]
    )

    # Baseline includes each neighbour's k-distance floor.
    row_baseline = (
        mean_neighbour_lrd *
        np.mean(neighbour_k, axis=1)
    )

    reconstructed_scores = (
        row_baseline +
        np.sum(row_contributions, axis=1)
    )

    errors = np.abs(reconstructed_scores - lof_scores)

    relative_errors = errors / np.maximum(
        np.abs(lof_scores),
        1e-12
    )

    batch_max_error = float(np.max(errors))
    batch_max_relative = float(np.max(relative_errors))

    max_reconstruction_error = max(
        max_reconstruction_error,
        batch_max_error
    )

    max_relative_error = max(
        max_relative_error,
        batch_max_relative
    )

    # Do not silently accept a failed mathematical check.
    if batch_max_relative > 1e-4:
        raise ValueError(
            "Reconstruction failed in batch "
            f"{batch_number}. "
            f"Maximum relative error: {batch_max_relative}"
        )

    # Overall aggregation.
    overall_sum += np.sum(
        row_contributions,
        axis=0,
        dtype=np.float64
    )

    overall_count += len(X)

    # Category aggregation.
    for category in np.unique(categories):

        mask = categories == category
        count = int(np.sum(mask))

        if category not in category_sums:
            category_sums[category] = np.zeros(
                len(FEATURES),
                dtype=np.float64
            )
            category_counts[category] = 0
            category_score_sums[category] = 0.0
            category_baseline_sums[category] = 0.0

        category_sums[category] += np.sum(
            row_contributions[mask],
            axis=0,
            dtype=np.float64
        )

        category_counts[category] += count

        category_score_sums[category] += float(
            np.sum(lof_scores[mask], dtype=np.float64)
        )

        category_baseline_sums[category] += float(
            np.sum(row_baseline[mask], dtype=np.float64)
        )

    benign_processed += int(np.sum(labels == 0))
    attack_processed += int(np.sum(labels == 1))
    processed += len(X)

    if batch_number % 10 == 0 or processed == total_records:
        print(
            f"Processed: {processed:,} / {total_records:,} "
            f"({processed / total_records * 100:.2f}%)"
        )


# ============================================================
# OVERALL FEATURE IMPORTANCE
# ============================================================

overall_importance = overall_sum / overall_count

overall_df = pd.DataFrame({
    "Feature": FEATURES,
    "Mean_Distance_Contribution": overall_importance
})

overall_df = overall_df.sort_values(
    "Mean_Distance_Contribution",
    ascending=False
).reset_index(drop=True)

overall_df.insert(
    0,
    "Rank",
    np.arange(1, len(overall_df) + 1)
)

overall_df.to_csv(
    OUTPUT_DIR / "overall_feature_importance.csv",
    index=False
)


# ============================================================
# CATEGORY-WISE FEATURE IMPORTANCE
# ============================================================

category_rows = []
top_feature_rows = []

for category, feature_sum in category_sums.items():

    count = category_counts[category]
    importance = feature_sum / count

    ranking = np.argsort(importance)[::-1]

    for rank, feature_index in enumerate(ranking, start=1):
        category_rows.append({
            "Attack_Category": category,
            "Records": count,
            "Rank": rank,
            "Feature": FEATURES[feature_index],
            "Mean_Distance_Contribution": float(
                importance[feature_index]
            )
        })

    top_index = int(ranking[0])

    top_feature_rows.append({
        "Attack_Category": category,
        "Records": count,
        "Most_Important_Feature": FEATURES[top_index],
        "Highest_Feature_Importance": float(
            importance[top_index]
        ),
        "Mean_LOF_Score": (
            category_score_sums[category] / count
        ),
        "Mean_Local_Baseline": (
            category_baseline_sums[category] / count
        )
    })

category_ranking_df = pd.DataFrame(category_rows)

category_ranking_df.to_csv(
    OUTPUT_DIR / "category_feature_rankings.csv",
    index=False
)

top_features_df = pd.DataFrame(top_feature_rows)

top_features_df.to_csv(
    OUTPUT_DIR / "most_important_feature_by_category.csv",
    index=False
)


# ============================================================
# CROSS-CATEGORY FEATURE STABILITY
# ============================================================

attack_rankings = category_ranking_df[
    category_ranking_df["Attack_Category"] != "Benign_Final"
].copy()

attack_categories = sorted(
    attack_rankings["Attack_Category"].unique()
)

stability_rows = []

for feature in FEATURES:

    rows = attack_rankings[
        attack_rankings["Feature"] == feature
    ]

    ranks = rows["Rank"].to_numpy()
    values = rows["Mean_Distance_Contribution"].to_numpy()

    stability_rows.append({
        "Feature": feature,
        "Mean_Category_Importance": float(np.mean(values)),
        "Median_Category_Importance": float(np.median(values)),
        "Categories_Top_5": int(np.sum(ranks <= 5)),
        "Categories_Top_10": int(np.sum(ranks <= 10)),
        "Mean_Category_Rank": float(np.mean(ranks)),
        "Top_5_Percentage": float(np.mean(ranks <= 5) * 100),
        "Top_10_Percentage": float(np.mean(ranks <= 10) * 100)
    })

stability_df = pd.DataFrame(stability_rows)

stability_df = stability_df.sort_values(
    "Mean_Category_Importance",
    ascending=False
).reset_index(drop=True)

stability_df.to_csv(
    OUTPUT_DIR / "cross_category_feature_stability.csv",
    index=False
)


# ============================================================
# VERIFICATION
# ============================================================

category_total = sum(category_counts.values())

summary = {
    "model": "HNSW-based Approximate LOF",
    "experiment": "B",
    "method": (
        "Fixed-neighbour Euclidean distance decomposition; "
        "not SHAP"
    ),
    "validation_records_expected": int(total_records),
    "validation_records_processed": int(processed),
    "benign_records_processed": int(benign_processed),
    "attack_records_processed": int(attack_processed),
    "features": len(FEATURES),
    "neighbours": K,
    "attack_categories": len(attack_categories),
    "category_record_totals_verified": (
        category_total == total_records
    ),
    "all_records_processed": processed == total_records,
    "maximum_absolute_reconstruction_error": max_reconstruction_error,
    "maximum_relative_reconstruction_error": max_relative_error,
    "all_reconstruction_checks_passed": True,
    "outputs": [
        "overall_feature_importance.csv",
        "category_feature_rankings.csv",
        "most_important_feature_by_category.csv",
        "cross_category_feature_stability.csv"
    ]
}

if processed != total_records or category_total != total_records:
    raise ValueError("Final record-count verification failed.")

if benign_processed + attack_processed != total_records:
    raise ValueError("Label totals do not match validation records.")

with open(
    OUTPUT_DIR / "lof_feature_attribution_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)


# ============================================================
# TERMINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("LOF FEATURE ATTRIBUTION COMPLETED")
print("=" * 65)

print(json.dumps(summary, indent=4))

print("\nTOP 15 OVERALL FEATURES")
print(overall_df.head(15).to_string(index=False))

print("\nMOST IMPORTANT FEATURE BY ATTACK CATEGORY")
print(top_features_df.to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)
