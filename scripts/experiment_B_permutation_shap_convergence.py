
import json
import time
from pathlib import Path

import joblib
import hnswlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from scipy.stats import spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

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

TRAIN_PATH = ROOT / "dataset/experiment_B/processed/train.parquet"
VALIDATION_PATH = ROOT / "dataset/experiment_B/processed/validation.parquet"

OCSVM_PATH = (
    ROOT / "results/experiment_B/ocsvm_nu_tuning/"
    "best_approximate_ocsvm_model.joblib"
)

LOF_INDEX_PATH = (
    ROOT / "results/experiment_B/lof_baseline/lof_hnsw_index.bin"
)

LOF_K_DISTANCE_PATH = (
    ROOT / "results/experiment_B/lof_tuning/best_k_distance.npy"
)

LOF_LRD_PATH = (
    ROOT / "results/experiment_B/lof_tuning/best_training_lrd.npy"
)

OUTPUT_DIR = (
    ROOT / "results/experiment_B/permutation_shap_convergence_v2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BACKGROUND_SIZE = 50
RECORDS_PER_CATEGORY = 3
PERMUTATION_SETTINGS = [5, 10]

K = 20
EF_SEARCH = 100
BATCH_SIZE = 50000


# ============================================================
# REPRODUCIBILITY
# ============================================================

rng = np.random.default_rng(SEED)

print("=" * 70)
print("EXPERIMENT B - PERMUTATION SHAP CONVERGENCE")
print("=" * 70)

print("SHAP version:", shap.__version__)
print("Features:", len(FEATURES))
print("Background records:", BACKGROUND_SIZE)
print("Records per category:", RECORDS_PER_CATEGORY)
print("Permutation settings:", PERMUTATION_SETTINGS)


# ============================================================
# VALIDATE INPUT FILES
# ============================================================

for path in [
    TRAIN_PATH,
    VALIDATION_PATH,
    OCSVM_PATH,
    LOF_INDEX_PATH,
    LOF_K_DISTANCE_PATH,
    LOF_LRD_PATH
]:
    if not path.exists():
        raise FileNotFoundError(path)

train_parquet = pq.ParquetFile(TRAIN_PATH)
validation_parquet = pq.ParquetFile(VALIDATION_PATH)

missing_train = set(FEATURES) - set(train_parquet.schema.names)

if missing_train:
    raise ValueError(
        f"Training file missing features: {sorted(missing_train)}"
    )

required_validation = FEATURES + ["Label", "Attack_Category"]

missing_validation = (
    set(required_validation) -
    set(validation_parquet.schema.names)
)

if missing_validation:
    raise ValueError(
        "Validation file missing columns: "
        f"{sorted(missing_validation)}"
    )

print("\nTraining records:", f"{train_parquet.metadata.num_rows:,}")
print("Validation records:", f"{validation_parquet.metadata.num_rows:,}")


# ============================================================
# UNIFORM RESERVOIR UPDATE
# ============================================================

def update_reservoir(
    existing,
    seen_before,
    new_rows,
    capacity,
    random_generator
):
    """
    Uniformly maintain a reservoir from all records seen so far.

    Uses a hypergeometric draw to determine how many records
    in the updated reservoir must come from the new batch.
    """

    new_count = len(new_rows)

    if new_count == 0:
        return existing, seen_before

    total_seen = seen_before + new_count
    target_size = min(capacity, total_seen)

    old_reservoir_size = len(existing)

    new_selected_count = int(
        random_generator.hypergeometric(
            ngood=new_count,
            nbad=seen_before,
            nsample=target_size
        )
    )

    old_selected_count = target_size - new_selected_count

    if old_selected_count > 0:
        old_indices = random_generator.choice(
            old_reservoir_size,
            size=old_selected_count,
            replace=False
        )

        selected_old = existing.iloc[old_indices]

    else:
        selected_old = existing.iloc[:0]

    if new_selected_count > 0:
        new_indices = random_generator.choice(
            new_count,
            size=new_selected_count,
            replace=False
        )

        selected_new = new_rows.iloc[new_indices]

    else:
        selected_new = new_rows.iloc[:0]

    updated = pd.concat(
        [selected_old, selected_new],
        ignore_index=True
    )

    return updated, total_seen


# ============================================================
# SELECT BENIGN TRAINING BACKGROUND
# ============================================================

print("\nSelecting benign training background...")

background_reservoir = pd.DataFrame(columns=FEATURES)
training_seen = 0

background_rng = np.random.default_rng(SEED)

for batch_number, batch in enumerate(
    train_parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES
    ),
    start=1
):
    frame = batch.to_pandas()

    background_reservoir, training_seen = update_reservoir(
        background_reservoir,
        training_seen,
        frame,
        BACKGROUND_SIZE,
        background_rng
    )

    if batch_number % 10 == 0:
        print(
            "Background records scanned:",
            f"{training_seen:,}"
        )

if training_seen != train_parquet.metadata.num_rows:
    raise ValueError("Not all training records were scanned.")

if len(background_reservoir) != BACKGROUND_SIZE:
    raise ValueError("Incorrect background reservoir size.")

background = background_reservoir[
    FEATURES
].to_numpy(dtype=np.float32)

if not np.isfinite(background).all():
    raise ValueError("Background contains non-finite values.")

print("Benign background selected:", len(background))
print("Training records scanned:", f"{training_seen:,}")


# ============================================================
# SELECT VALIDATION RECORDS BY CATEGORY
# ============================================================

print("\nSelecting validation records by category...")

category_reservoirs = {}
category_seen = {}

category_rng = np.random.default_rng(SEED + 1)

for batch_number, batch in enumerate(
    validation_parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_validation
    ),
    start=1
):
    frame = batch.to_pandas()

    for category, group in frame.groupby(
        "Attack_Category",
        sort=False
    ):

        category = str(category)

        if category not in category_reservoirs:
            category_reservoirs[category] = pd.DataFrame(
                columns=required_validation
            )
            category_seen[category] = 0

        updated, seen = update_reservoir(
            category_reservoirs[category],
            category_seen[category],
            group.reset_index(drop=True),
            RECORDS_PER_CATEGORY,
            category_rng
        )

        category_reservoirs[category] = updated
        category_seen[category] = seen

    if batch_number % 20 == 0:
        print(
            "Validation records scanned:",
            f"{min(batch_number * BATCH_SIZE, validation_parquet.metadata.num_rows):,}",
            "/",
            f"{validation_parquet.metadata.num_rows:,}"
        )

selected_frames = []

for category in sorted(category_reservoirs):

    selected = category_reservoirs[category]

    if len(selected) != RECORDS_PER_CATEGORY:
        raise ValueError(
            f"Insufficient selected records for {category}."
        )

    selected_frames.append(selected)

validation_df = pd.concat(
    selected_frames,
    ignore_index=True
)

validation_df = validation_df.reset_index(drop=True)

attack_categories = sorted(
    validation_df.loc[
        validation_df["Label"] == 1,
        "Attack_Category"
    ].unique()
)

if len(attack_categories) != 33:
    raise ValueError(
        f"Expected 33 attack categories, found {len(attack_categories)}."
    )

X_explain = validation_df[
    FEATURES
].to_numpy(dtype=np.float32)

if not np.isfinite(X_explain).all():
    raise ValueError("Validation sample contains non-finite values.")

validation_df.to_csv(
    OUTPUT_DIR / "convergence_validation_records.csv",
    index=False
)

print("\nSelected validation records:", len(validation_df))
print("Attack categories:", len(attack_categories))
print("Benign records:", int((validation_df["Label"] == 0).sum()))
print("Attack records:", int((validation_df["Label"] == 1).sum()))


# ============================================================
# LOAD OCSVM
# ============================================================

print("\nLoading Approximate OCSVM...")

ocsvm_package = joblib.load(OCSVM_PATH)

rff = ocsvm_package["rff"]
ocsvm_model = ocsvm_package["model"]


def ocsvm_score(X):

    X = np.asarray(X, dtype=np.float32)

    transformed = rff.transform(X)

    return np.asarray(
        -ocsvm_model.decision_function(transformed)
    ).reshape(-1)


print("OCSVM loaded.")


# ============================================================
# LOAD APPROXIMATE LOF
# ============================================================

print("\nLoading Approximate LOF...")

lof_index = hnswlib.Index(
    space="l2",
    dim=len(FEATURES)
)

lof_index.load_index(str(LOF_INDEX_PATH))
lof_index.set_ef(EF_SEARCH)

training_k_distance = np.load(
    LOF_K_DISTANCE_PATH
).astype(np.float32)

training_lrd = np.load(
    LOF_LRD_PATH
).astype(np.float32)

if len(training_k_distance) != lof_index.get_current_count():
    raise ValueError("LOF k-distance array size mismatch.")

if len(training_lrd) != lof_index.get_current_count():
    raise ValueError("LOF LRD array size mismatch.")


def lof_score(X):

    X = np.ascontiguousarray(
        X,
        dtype=np.float32
    )

    neighbour_ids, squared_distances = lof_index.knn_query(
        X,
        k=K,
        num_threads=2
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0.0)
    )

    neighbour_k = training_k_distance[neighbour_ids]
    neighbour_lrd = training_lrd[neighbour_ids]

    reachability = np.maximum(
        distances,
        neighbour_k
    )

    mean_neighbour_lrd = np.mean(
        neighbour_lrd,
        axis=1
    )

    return (
        mean_neighbour_lrd *
        np.mean(reachability, axis=1)
    )


print("LOF loaded.")


# ============================================================
# VERIFY MODEL FUNCTIONS
# ============================================================

for name, function in [
    ("OCSVM", ocsvm_score),
    ("LOF", lof_score)
]:

    scores = function(X_explain)

    if len(scores) != len(X_explain):
        raise ValueError(f"{name}: invalid output length.")

    if not np.isfinite(scores).all():
        raise ValueError(f"{name}: non-finite scores.")

    print(name, "scoring function verified.")


# ============================================================
# RUN CONVERGENCE EXPERIMENTS
# ============================================================

model_functions = [
    ("OCSVM", ocsvm_score),
    ("LOF", lof_score)
]

benchmark_results = []
all_rankings = {}

for model_name, score_function in model_functions:

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    model_key = model_name.lower()

    masker = shap.maskers.Independent(
        background,
        max_samples=BACKGROUND_SIZE
    )

    all_rankings[model_name] = {}

    for permutations in PERMUTATION_SETTINGS:

        print(
            f"\nRunning {model_name} with "
            f"{permutations} permutations..."
        )

        explainer = shap.PermutationExplainer(
            score_function,
            masker,
            feature_names=FEATURES,
            seed=SEED
        )

        max_evals = (
            2 * len(FEATURES) * permutations + 1
        )

        contribution_rows = []
        start_time = time.perf_counter()

        max_relative_error = 0.0

        for record_index in range(len(X_explain)):

            row = X_explain[
                record_index:record_index + 1
            ]

            record_start = time.perf_counter()

            explanation = explainer(
                row,
                max_evals=max_evals,
                silent=True
            )

            elapsed = (
                time.perf_counter() - record_start
            )

            shap_values = np.asarray(
                explanation.values
            ).reshape(-1)

            base_value = float(
                np.asarray(
                    explanation.base_values
                ).reshape(-1)[0]
            )

            actual_score = float(
                score_function(row)[0]
            )

            reconstructed_score = (
                base_value + np.sum(shap_values)
            )

            absolute_error = abs(
                actual_score - reconstructed_score
            )

            relative_error = (
                absolute_error /
                max(abs(actual_score), 1e-12)
            )

            max_relative_error = max(
                max_relative_error,
                relative_error
            )

            row_data = {
                "Record_Index": record_index,
                "Label": int(
                    validation_df.iloc[record_index]["Label"]
                ),
                "Attack_Category": str(
                    validation_df.iloc[record_index]["Attack_Category"]
                ),
                "Base_Value": base_value,
                "Model_Score": actual_score,
                "Reconstructed_Score": reconstructed_score,
                "Absolute_Additivity_Error": absolute_error,
                "Relative_Additivity_Error": relative_error,
                "Explanation_Time_Seconds": elapsed
            }

            for feature_index, feature in enumerate(FEATURES):
                row_data[feature] = float(
                    shap_values[feature_index]
                )

            contribution_rows.append(row_data)

            if (
                (record_index + 1) % 10 == 0
                or record_index + 1 == len(X_explain)
            ):
                print(
                    f"{model_name} | permutations={permutations} "
                    f"| {record_index + 1}/{len(X_explain)} "
                    f"| {elapsed:.2f}s"
                )

        total_elapsed = (
            time.perf_counter() - start_time
        )

        result_df = pd.DataFrame(contribution_rows)

        output_prefix = (
            f"{model_key}_permutation_{permutations}"
        )

        result_df.to_csv(
            OUTPUT_DIR / f"{output_prefix}_values.csv",
            index=False
        )

        shap_matrix = result_df[FEATURES].to_numpy(
            dtype=np.float64
        )

        importance = np.mean(
            np.abs(shap_matrix),
            axis=0
        )

        ranking_df = pd.DataFrame({
            "Feature": FEATURES,
            "Mean_Absolute_SHAP": importance
        }).sort_values(
            "Mean_Absolute_SHAP",
            ascending=False
        ).reset_index(drop=True)

        ranking_df.insert(
            0,
            "Rank",
            np.arange(1, len(ranking_df) + 1)
        )

        ranking_df.to_csv(
            OUTPUT_DIR / f"{output_prefix}_ranking.csv",
            index=False
        )

        all_rankings[model_name][permutations] = ranking_df

        result = {
            "model": model_name,
            "permutations": permutations,
            "background_records": BACKGROUND_SIZE,
            "explained_records": len(X_explain),
            "features": len(FEATURES),
            "max_evaluations_per_record": max_evals,
            "total_runtime_seconds": total_elapsed,
            "mean_runtime_per_record_seconds": (
                total_elapsed / len(X_explain)
            ),
            "maximum_relative_additivity_error": (
                max_relative_error
            ),
            "top_10_features": ranking_df.head(10)[
                "Feature"
            ].tolist()
        }

        benchmark_results.append(result)

        print("\nTOP 10 FEATURES")
        print(ranking_df.head(10).to_string(index=False))

        print("\nRESULT")
        print(json.dumps(result, indent=4))


# ============================================================
# RANKING STABILITY: 5 VS 10 PERMUTATIONS
# ============================================================

stability_results = []

for model_name in all_rankings:

    ranking_5 = all_rankings[model_name][5]
    ranking_10 = all_rankings[model_name][10]

    rank_5_map = dict(
        zip(ranking_5["Feature"], ranking_5["Rank"])
    )

    rank_10_map = dict(
        zip(ranking_10["Feature"], ranking_10["Rank"])
    )

    values_5 = [
        rank_5_map[feature] for feature in FEATURES
    ]

    values_10 = [
        rank_10_map[feature] for feature in FEATURES
    ]

    correlation, p_value = spearmanr(
        values_5,
        values_10
    )

    top5_5 = set(ranking_5.head(5)["Feature"])
    top5_10 = set(ranking_10.head(5)["Feature"])

    top10_5 = set(ranking_5.head(10)["Feature"])
    top10_10 = set(ranking_10.head(10)["Feature"])

    stability_results.append({
        "Model": model_name,
        "Spearman_Rank_Correlation": float(correlation),
        "Spearman_P_Value": float(p_value),
        "Top_5_Overlap": len(top5_5.intersection(top5_10)),
        "Top_10_Overlap": len(top10_5.intersection(top10_10)),
        "Top_5_Overlap_Percentage": (
            len(top5_5.intersection(top5_10)) / 5 * 100
        ),
        "Top_10_Overlap_Percentage": (
            len(top10_5.intersection(top10_10)) / 10 * 100
        )
    })

stability_df = pd.DataFrame(stability_results)

stability_df.to_csv(
    OUTPUT_DIR / "permutation_ranking_stability.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

summary = {
    "experiment": "B",
    "method": "SHAP PermutationExplainer",
    "shap_version": shap.__version__,
    "features": len(FEATURES),
    "background_records": BACKGROUND_SIZE,
    "validation_records": len(X_explain),
    "attack_categories": len(attack_categories),
    "records_per_category": RECORDS_PER_CATEGORY,
    "permutation_settings": PERMUTATION_SETTINGS,
    "models": benchmark_results,
    "ranking_stability": stability_results,
    "full_validation_run_approved": False,
    "note": (
        "Convergence benchmark only. "
        "This benchmark does not establish stability across "
        "all validation records or background choices."
    )
}

with open(
    OUTPUT_DIR / "convergence_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("PERMUTATION SHAP CONVERGENCE COMPLETED")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nRANKING STABILITY")
print(stability_df.to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)
