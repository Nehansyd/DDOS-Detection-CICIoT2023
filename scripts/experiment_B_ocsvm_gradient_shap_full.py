
from pathlib import Path
import json
import os
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT / "results/experiment_B/ocsvm_nu_tuning/"
    / "best_approximate_ocsvm_model.joblib"
)

TRAIN_PATH = (
    PROJECT / "dataset/experiment_B/processed/train.parquet"
)

VALIDATION_PATH = (
    PROJECT / "dataset/experiment_B/processed/validation.parquet"
)

OUTPUT_DIR = (
    PROJECT / "results/experiment_B/"
    / "ocsvm_gradient_shap_full_validation_v1"
)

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

EXPECTED_TRAIN = 769553
EXPECTED_VALIDATION = 23001190

BATCH_SIZE = 512
BACKGROUND_DRAWS = 10
CHECKPOINT_EVERY = 100
RANDOM_SEED = 42

COMPONENTS = 1024
FEATURE_COUNT = len(FEATURES)

DEVICE = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# ============================================================
# MODEL
# ============================================================

class DifferentiableOCSVM(torch.nn.Module):

    def __init__(self, weights, offsets, coefficients, model_offset):
        super().__init__()

        self.register_buffer("weights", weights)
        self.register_buffer("offsets", offsets)
        self.register_buffer("coefficients", coefficients)

        self.register_buffer(
            "model_offset",
            torch.tensor(
                model_offset,
                dtype=torch.float32,
                device=weights.device
            )
        )

        self.scale = np.sqrt(2.0 / COMPONENTS)

    def forward(self, x):

        transformed = torch.cos(
            x @ self.weights + self.offsets
        ) * self.scale

        decision = (
            transformed @ self.coefficients
            - self.model_offset
        )

        # Explain anomaly score, not normality score.
        return -decision.reshape(-1, 1)


# ============================================================
# CHECKPOINT HELPERS
# ============================================================

def save_checkpoint(path, data):

    temporary = path.with_name(path.name + ".tmp")

    with open(temporary, "wb") as file:
        np.savez_compressed(file, **data)

    os.replace(temporary, path)


def save_json(path, data):

    temporary = path.with_name(path.name + ".tmp")

    with open(temporary, "w") as file:
        json.dump(data, file, indent=4)

    os.replace(temporary, path)


def save_state(
    checkpoint_path,
    processed,
    next_batch,
    total_abs,
    total_signed,
    category_names,
    category_counts,
    category_abs,
    category_signed
):

    save_checkpoint(
        checkpoint_path,
        {
            "processed": np.array(processed),
            "next_batch": np.array(next_batch),
            "total_abs": total_abs,
            "total_signed": total_signed,
            "category_names": np.array(category_names, dtype=str),
            "category_counts": category_counts,
            "category_abs": category_abs,
            "category_signed": category_signed
        }
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("EXPERIMENT B — ORIGINAL-FEATURE GRADIENT SHAP")
    print("=" * 70)

    for path in [MODEL_PATH, TRAIN_PATH, VALIDATION_PATH]:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    FINAL_FILE = OUTPUT_DIR / "gradient_shap_summary.json"
    CHECKPOINT_FILE = OUTPUT_DIR / "gradient_shap_checkpoint.npz"
    EXPLANATION_FILE = OUTPUT_DIR / "validation_shap_values.f32"
    BACKGROUND_FILE = OUTPUT_DIR / "background_training_data.f32"

    if FINAL_FILE.exists():
        raise FileExistsError(
            "Completed results already exist. "
            "Use a new output folder for another run."
        )

    expected_explanation_bytes = (
        EXPECTED_VALIDATION * FEATURE_COUNT * 4
    )

    expected_background_bytes = (
        EXPECTED_TRAIN * FEATURE_COUNT * 4
    )

    free_bytes = shutil.disk_usage(OUTPUT_DIR).free

    required_bytes = (
        expected_explanation_bytes
        + expected_background_bytes
        + 500_000_000
    )

    if free_bytes < required_bytes:
        raise OSError(
            "Insufficient free disk space. "
            f"Required approximately {required_bytes / 1e9:.2f} GB; "
            f"available {free_bytes / 1e9:.2f} GB."
        )

    print("\n1. Loading saved OCSVM...")

    import joblib

    package = joblib.load(MODEL_PATH)

    rff = package["rff"]
    model = package["model"]

    if rff.n_features_in_ != FEATURE_COUNT:
        raise ValueError("Unexpected input feature count.")

    if rff.n_components != COMPONENTS:
        raise ValueError("Unexpected RFF dimension.")

    weights = torch.tensor(
        rff.random_weights_,
        dtype=torch.float32,
        device=DEVICE
    )

    offsets = torch.tensor(
        rff.random_offset_,
        dtype=torch.float32,
        device=DEVICE
    )

    coefficients = torch.tensor(
        model.coef_.reshape(-1),
        dtype=torch.float32,
        device=DEVICE
    )

    model_offset = float(
        np.asarray(model.offset_).reshape(-1)[0]
    )

    torch_model = DifferentiableOCSVM(
        weights,
        offsets,
        coefficients,
        model_offset
    )

    torch_model.eval()

    print("[PASS] Saved model loaded.")
    print("Device:", DEVICE)
    print("Original features:", FEATURE_COUNT)
    print("RFF components:", COMPONENTS)

    # --------------------------------------------------------
    # LOAD FULL BENIGN TRAINING BACKGROUND
    # --------------------------------------------------------

    print("\n2. Loading complete benign training background...")

    if BACKGROUND_FILE.exists():

        if BACKGROUND_FILE.stat().st_size != expected_background_bytes:
            raise ValueError("Existing background file has wrong size.")

        background_array = np.memmap(
            BACKGROUND_FILE,
            dtype=np.float32,
            mode="r",
            shape=(EXPECTED_TRAIN, FEATURE_COUNT)
        )

        print("[PASS] Existing complete background reused.")

    else:

        training_parquet = pq.ParquetFile(TRAIN_PATH)

        background_array = np.memmap(
            BACKGROUND_FILE,
            dtype=np.float32,
            mode="w+",
            shape=(EXPECTED_TRAIN, FEATURE_COUNT)
        )

        position = 0

        for batch in training_parquet.iter_batches(
            batch_size=10000,
            columns=FEATURES + ["Label"]
        ):

            frame = batch.to_pandas()

            if not (frame["Label"] == 0).all():
                raise ValueError(
                    "Training background contains attack records."
                )

            values = frame[FEATURES].to_numpy(
                dtype=np.float32
            )

            end = position + len(values)

            if end > EXPECTED_TRAIN:
                raise ValueError("Training record count exceeded.")

            background_array[position:end] = values
            position = end

            print(
                f"Background records: "
                f"{position:,}/{EXPECTED_TRAIN:,}"
            )

            del frame, values

        background_array.flush()

        if position != EXPECTED_TRAIN:
            raise ValueError(
                f"Expected {EXPECTED_TRAIN:,} training records; "
                f"found {position:,}."
            )

        print("[PASS] All benign training records loaded.")

    # --------------------------------------------------------
    # PREPARE EXPLANATION STORAGE
    # --------------------------------------------------------

    print("\n3. Preparing full explanation storage...")

    if EXPLANATION_FILE.exists():

        if EXPLANATION_FILE.stat().st_size != expected_explanation_bytes:
            raise ValueError(
                "Existing explanation file has incorrect size."
            )

        explanations = np.memmap(
            EXPLANATION_FILE,
            dtype=np.float32,
            mode="r+",
            shape=(EXPECTED_VALIDATION, FEATURE_COUNT)
        )

    else:

        explanations = np.memmap(
            EXPLANATION_FILE,
            dtype=np.float32,
            mode="w+",
            shape=(EXPECTED_VALIDATION, FEATURE_COUNT)
        )

    print("[PASS] Individual explanation storage ready.")
    print(
        "Expected explanation storage:",
        f"{expected_explanation_bytes / 1e9:.2f} GB"
    )

    # --------------------------------------------------------
    # RESTORE OR INITIALIZE AGGREGATES
    # --------------------------------------------------------

    total_abs = np.zeros(FEATURE_COUNT, dtype=np.float64)
    total_signed = np.zeros(FEATURE_COUNT, dtype=np.float64)

    category_state = {}
    processed = 0
    next_batch = 0

    if CHECKPOINT_FILE.exists():

        print("\n4. Restoring checkpoint...")

        checkpoint = np.load(
            CHECKPOINT_FILE,
            allow_pickle=False
        )

        processed = int(checkpoint["processed"])
        next_batch = int(checkpoint["next_batch"])

        total_abs = checkpoint["total_abs"].copy()
        total_signed = checkpoint["total_signed"].copy()

        names = checkpoint["category_names"].tolist()

        for i, name in enumerate(names):

            category_state[str(name)] = [
                int(checkpoint["category_counts"][i]),
                checkpoint["category_abs"][i].copy(),
                checkpoint["category_signed"][i].copy()
            ]

        if processed > EXPECTED_VALIDATION:
            raise ValueError("Invalid checkpoint record count.")

        print("[RESUME] Previously processed:", f"{processed:,}")

    else:

        print("\n4. Starting a new explanation run...")

    # --------------------------------------------------------
    # VALIDATION ITERATION
    # --------------------------------------------------------

    print("\n5. Calculating Gradient SHAP...")

    validation_parquet = pq.ParquetFile(VALIDATION_PATH)

    for batch_number, batch in enumerate(
        validation_parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=FEATURES + ["Attack_Category"]
        )
    ):

        if batch_number < next_batch:
            continue

        frame = batch.to_pandas()

        X = frame[FEATURES].to_numpy(
            dtype=np.float32
        )

        categories = frame["Attack_Category"].astype(
            str
        ).to_numpy()

        row_count = len(X)

        if processed + row_count > EXPECTED_VALIDATION:
            raise ValueError("Validation record count exceeded.")

        # Fixed seed per batch makes resumed runs reproducible.
        rng = np.random.default_rng(
            RANDOM_SEED + batch_number
        )

        # Select background rows from the COMPLETE benign
        # training population, with replacement.
        background_indices = rng.integers(
            0,
            EXPECTED_TRAIN,
            size=(row_count, BACKGROUND_DRAWS)
        )

        baseline = np.asarray(
            background_array[background_indices],
            dtype=np.float32
        )

        x_repeated = np.repeat(
            X[:, None, :],
            BACKGROUND_DRAWS,
            axis=1
        )

        alpha = rng.random(
            (row_count, BACKGROUND_DRAWS, 1),
            dtype=np.float32
        )

        interpolated = (
            baseline
            + alpha * (x_repeated - baseline)
        )

        interpolated = interpolated.reshape(
            row_count * BACKGROUND_DRAWS,
            FEATURE_COUNT
        )

        interpolated_tensor = torch.tensor(
            interpolated,
            dtype=torch.float32,
            device=DEVICE,
            requires_grad=True
        )

        # Gradient SHAP path-gradient calculation.
        torch_model.zero_grad(set_to_none=True)

        scores = torch_model(interpolated_tensor)

        gradients = torch.autograd.grad(
            outputs=scores.sum(),
            inputs=interpolated_tensor,
            create_graph=False,
            retain_graph=False
        )[0]

        gradients = gradients.detach().cpu().numpy()

        gradients = gradients.reshape(
            row_count,
            BACKGROUND_DRAWS,
            FEATURE_COUNT
        )

        # Average feature attributions across background draws.
        shap_values = np.mean(
            (x_repeated - baseline) * gradients,
            axis=1
        ).astype(np.float32)

        # Save every validation record's 39 explanations.
        end_position = processed + row_count

        explanations[processed:end_position] = shap_values

        total_abs += np.abs(shap_values).sum(
            axis=0,
            dtype=np.float64
        )

        total_signed += shap_values.sum(
            axis=0,
            dtype=np.float64
        )

        # Category-level aggregates.
        unique_categories = np.unique(categories)

        for category_name in unique_categories:

            mask = categories == category_name

            count = int(mask.sum())

            if category_name not in category_state:

                category_state[category_name] = [
                    0,
                    np.zeros(FEATURE_COUNT, dtype=np.float64),
                    np.zeros(FEATURE_COUNT, dtype=np.float64)
                ]

            category_state[category_name][0] += count

            category_state[category_name][1] += (
                np.abs(shap_values[mask]).sum(
                    axis=0,
                    dtype=np.float64
                )
            )

            category_state[category_name][2] += (
                shap_values[mask].sum(
                    axis=0,
                    dtype=np.float64
                )
            )

        processed = end_position

        del (
            frame,
            X,
            categories,
            baseline,
            x_repeated,
            alpha,
            interpolated,
            interpolated_tensor,
            scores,
            gradients,
            shap_values
        )

        if (
            batch_number + 1
        ) % CHECKPOINT_EVERY == 0:

            explanations.flush()

            category_names = list(category_state.keys())

            save_state(
                CHECKPOINT_FILE,
                processed,
                batch_number + 1,
                total_abs,
                total_signed,
                category_names,
                np.array(
                    [category_state[n][0] for n in category_names],
                    dtype=np.int64
                ),
                np.stack(
                    [category_state[n][1] for n in category_names]
                ),
                np.stack(
                    [category_state[n][2] for n in category_names]
                )
            )

            print(
                f"Validation progress: "
                f"{processed:,}/{EXPECTED_VALIDATION:,} "
                f"({processed / EXPECTED_VALIDATION * 100:.2f}%)"
            )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    explanations.flush()

    if processed != EXPECTED_VALIDATION:
        raise ValueError(
            f"Incomplete validation: {processed:,}/"
            f"{EXPECTED_VALIDATION:,}."
        )

    print("\n6. Saving final SHAP reports...")

    overall = pd.DataFrame({
        "Feature": FEATURES,
        "Mean_Absolute_SHAP": total_abs / processed,
        "Mean_Signed_SHAP": total_signed / processed
    })

    overall["Importance_Rank"] = (
        overall["Mean_Absolute_SHAP"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    overall = overall.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_feature_importance.csv",
        index=False
    )

    category_rows = []

    for category_name, state in category_state.items():

        count, abs_sum, signed_sum = state

        for index, feature in enumerate(FEATURES):

            category_rows.append({
                "Attack_Category": category_name,
                "Records": count,
                "Feature": feature,
                "Mean_Absolute_SHAP": abs_sum[index] / count,
                "Mean_Signed_SHAP": signed_sum[index] / count
            })

    category_df = pd.DataFrame(category_rows)

    category_df.to_csv(
        OUTPUT_DIR / "category_wise_feature_importance.csv",
        index=False
    )

    overall.head(39).to_csv(
        OUTPUT_DIR / "feature_ranking.csv",
        index=False
    )

    summary = {
        "experiment": "B",
        "model": "RFF-based Approximate One-Class SVM",
        "explanation_method": (
            "Monte Carlo Gradient SHAP using random interpolation "
            "paths and background records from the complete "
            "benign training population"
        ),
        "device": str(DEVICE),
        "original_feature_count": FEATURE_COUNT,
        "training_background_records": EXPECTED_TRAIN,
        "validation_records_explained": processed,
        "validation_coverage_percent": (
            processed / EXPECTED_VALIDATION * 100
        ),
        "background_draws_per_record": BACKGROUND_DRAWS,
        "random_validation_sampling": False,
        "background_sampling": (
            "Random draws with replacement from all benign "
            "training records"
        ),
        "individual_explanation_matrix_saved": True,
        "individual_explanation_shape": [
            processed,
            FEATURE_COUNT
        ],
        "individual_explanation_dtype": "float32",
        "feature_importance_measure": "Mean absolute SHAP value",
        "signed_contribution_measure": "Mean signed SHAP value",
        "random_seed": RANDOM_SEED,
        "outputs": [
            "background_training_data.f32",
            "validation_shap_values.f32",
            "overall_feature_importance.csv",
            "category_wise_feature_importance.csv",
            "feature_ranking.csv",
            "gradient_shap_checkpoint.npz"
        ],
        "limitations": (
            "Gradient SHAP is a Monte Carlo approximation. "
            "Ten background interpolation paths are used per "
            "validation record. Full validation coverage does "
            "not imply exhaustive exact Shapley values."
        )
    }

    save_json(FINAL_FILE, summary)

    print("\n" + "=" * 70)
    print("ORIGINAL-FEATURE GRADIENT SHAP COMPLETED")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nFeature ranking:")
    print(overall.to_string(index=False))

    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

