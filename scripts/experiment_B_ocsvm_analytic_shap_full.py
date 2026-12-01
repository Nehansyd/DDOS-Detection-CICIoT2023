
from pathlib import Path
import json
import os

import joblib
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

# Reuse the complete benign training background already saved.
EXISTING_BACKGROUND = (
    PROJECT / "results/experiment_B/"
    "ocsvm_gradient_shap_full_validation_v1/"
    "background_training_data.f32"
)

OUTPUT_DIR = (
    PROJECT / "results/experiment_B/"
    "ocsvm_analytic_shap_full_validation_v2"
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

FEATURE_COUNT = 39
COMPONENTS = 1024

BACKGROUND_DRAWS = 10
BATCH_SIZE = 512
CHECKPOINT_EVERY = 200
RANDOM_SEED = 42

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

        z = x @ self.weights + self.offsets

        decision = (
            self.scale * torch.cos(z) @ self.coefficients
            - self.model_offset
        )

        return -decision.reshape(-1)


# ============================================================
# HELPERS
# ============================================================

def atomic_checkpoint(path, data):

    temporary = path.with_name(path.name + ".tmp")

    with open(temporary, "wb") as file:
        np.savez_compressed(file, **data)

    os.replace(temporary, path)


def atomic_json(path, data):

    temporary = path.with_name(path.name + ".tmp")

    with open(temporary, "w") as file:
        json.dump(data, file, indent=4)

    os.replace(temporary, path)


def batches(path, columns, batch_size):

    return pq.ParquetFile(path).iter_batches(
        batch_size=batch_size,
        columns=columns
    )


def save_state(
    path,
    processed,
    next_batch,
    total_abs,
    total_signed,
    category_state,
    completeness_abs_sum,
    completeness_squared_sum,
    completeness_max,
    background_error_abs_sum,
    background_error_squared_sum,
    background_error_max
):

    names = list(category_state.keys())

    atomic_checkpoint(
        path,
        {
            "processed": np.array(processed),
            "next_batch": np.array(next_batch),
            "total_abs": total_abs,
            "total_signed": total_signed,
            "category_names": np.array(names, dtype=str),
            "category_counts": np.array(
                [category_state[n][0] for n in names],
                dtype=np.int64
            ),
            "category_abs": np.stack(
                [category_state[n][1] for n in names]
            ) if names else np.empty(
                (0, FEATURE_COUNT), dtype=np.float64
            ),
            "category_signed": np.stack(
                [category_state[n][2] for n in names]
            ) if names else np.empty(
                (0, FEATURE_COUNT), dtype=np.float64
            ),
            "completeness_abs_sum": np.array(completeness_abs_sum),
            "completeness_squared_sum": np.array(
                completeness_squared_sum
            ),
            "completeness_max": np.array(completeness_max),
            "background_error_abs_sum": np.array(
                background_error_abs_sum
            ),
            "background_error_squared_sum": np.array(
                background_error_squared_sum
            ),
            "background_error_max": np.array(background_error_max)
        }
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("EXPERIMENT B — ANALYTIC PATH SHAP")
    print("=" * 70)

    for path in [
        MODEL_PATH,
        TRAIN_PATH,
        VALIDATION_PATH,
        EXISTING_BACKGROUND
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    SUMMARY_FILE = OUTPUT_DIR / "analytic_shap_summary.json"
    CHECKPOINT_FILE = OUTPUT_DIR / "analytic_shap_checkpoint.npz"
    EXPLANATION_FILE = OUTPUT_DIR / "validation_shap_values.f32"

    if SUMMARY_FILE.exists():
        raise FileExistsError(
            "Completed results already exist. "
            "No existing results were changed."
        )

    expected_background_bytes = (
        EXPECTED_TRAIN * FEATURE_COUNT * 4
    )

    expected_explanation_bytes = (
        EXPECTED_VALIDATION * FEATURE_COUNT * 4
    )

    if EXISTING_BACKGROUND.stat().st_size != expected_background_bytes:
        raise ValueError("Background file size is incorrect.")

    free_bytes = __import__("shutil").disk_usage(OUTPUT_DIR).free

    required_bytes = expected_explanation_bytes + 500_000_000

    if free_bytes < required_bytes and not EXPLANATION_FILE.exists():
        raise OSError(
            f"Insufficient free disk space. "
            f"Need approximately {required_bytes / 1e9:.2f} GB."
        )

    print("\n1. Loading saved OCSVM...")

    package = joblib.load(MODEL_PATH)

    rff = package["rff"]
    model = package["model"]

    if rff.n_features_in_ != FEATURE_COUNT:
        raise ValueError("Incorrect feature count.")

    if rff.n_components != COMPONENTS:
        raise ValueError("Incorrect RFF component count.")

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

    scale = np.sqrt(2.0 / COMPONENTS)

    print("[PASS] Model loaded.")
    print("Device:", DEVICE)
    print("Original features:", FEATURE_COUNT)
    print("RFF components:", COMPONENTS)

    # --------------------------------------------------------
    # LOAD COMPLETE BACKGROUND
    # --------------------------------------------------------

    print("\n2. Opening complete benign training background...")

    background = np.memmap(
        EXISTING_BACKGROUND,
        dtype=np.float32,
        mode="r",
        shape=(EXPECTED_TRAIN, FEATURE_COUNT)
    )

    print("[PASS] All benign training records available.")
    print("Background records:", f"{EXPECTED_TRAIN:,}")

    # --------------------------------------------------------
    # CALCULATE FULL TRAINING EXPECTED MODEL OUTPUT
    # --------------------------------------------------------

    print("\n3. Calculating exact mean model output over training...")

    full_background_sum = 0.0
    full_background_count = 0

    with torch.no_grad():

        for batch in batches(
            TRAIN_PATH,
            FEATURES + ["Label"],
            10000
        ):

            frame = batch.to_pandas()

            if not (frame["Label"] == 0).all():
                raise ValueError(
                    "Training data contains non-benign records."
                )

            x = torch.tensor(
                frame[FEATURES].to_numpy(dtype=np.float32),
                dtype=torch.float32,
                device=DEVICE
            )

            scores = torch_model(x)

            full_background_sum += float(
                scores.sum().item()
            )

            full_background_count += len(frame)

            print(
                f"Training reference: "
                f"{full_background_count:,}/{EXPECTED_TRAIN:,}"
            )

            del frame, x, scores

    if full_background_count != EXPECTED_TRAIN:
        raise ValueError("Training background count mismatch.")

    full_expected_value = (
        full_background_sum / full_background_count
    )

    print("[PASS] Full training reference calculated.")
    print("Full expected anomaly score:", full_expected_value)

    # --------------------------------------------------------
    # EXPLANATION STORAGE
    # --------------------------------------------------------

    print("\n4. Preparing explanation storage...")

    if EXPLANATION_FILE.exists():

        if EXPLANATION_FILE.stat().st_size != expected_explanation_bytes:
            raise ValueError("Existing explanation file has wrong size.")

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

    # --------------------------------------------------------
    # RESTORE CHECKPOINT
    # --------------------------------------------------------

    total_abs = np.zeros(FEATURE_COUNT, dtype=np.float64)
    total_signed = np.zeros(FEATURE_COUNT, dtype=np.float64)

    category_state = {}

    processed = 0
    next_batch = 0

    completeness_abs_sum = 0.0
    completeness_squared_sum = 0.0
    completeness_max = 0.0

    background_error_abs_sum = 0.0
    background_error_squared_sum = 0.0
    background_error_max = 0.0

    if CHECKPOINT_FILE.exists():

        print("\n5. Restoring previous checkpoint...")

        saved = np.load(
            CHECKPOINT_FILE,
            allow_pickle=False
        )

        processed = int(saved["processed"])
        next_batch = int(saved["next_batch"])

        total_abs = saved["total_abs"].copy()
        total_signed = saved["total_signed"].copy()

        completeness_abs_sum = float(
            saved["completeness_abs_sum"]
        )
        completeness_squared_sum = float(
            saved["completeness_squared_sum"]
        )
        completeness_max = float(saved["completeness_max"])

        background_error_abs_sum = float(
            saved["background_error_abs_sum"]
        )
        background_error_squared_sum = float(
            saved["background_error_squared_sum"]
        )
        background_error_max = float(
            saved["background_error_max"]
        )

        names = saved["category_names"].tolist()

        for i, name in enumerate(names):

            category_state[str(name)] = [
                int(saved["category_counts"][i]),
                saved["category_abs"][i].copy(),
                saved["category_signed"][i].copy()
            ]

        if processed > EXPECTED_VALIDATION:
            raise ValueError("Invalid checkpoint position.")

        print("[RESUME] Previous records:", f"{processed:,}")

    else:

        print("\n5. Starting new analytic SHAP calculation...")

    # --------------------------------------------------------
    # ANALYTIC PATH INTEGRATION
    # --------------------------------------------------------

    print("\n6. Calculating original-feature SHAP...")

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

        x_np = frame[FEATURES].to_numpy(dtype=np.float32)

        categories = frame["Attack_Category"].astype(
            str
        ).to_numpy()

        n = len(x_np)

        if processed + n > EXPECTED_VALIDATION:
            raise ValueError("Validation record count exceeded.")

        # Each observation receives background draws from the
        # complete benign training population.
        rng = np.random.default_rng(
            RANDOM_SEED + batch_number
        )

        background_indices = rng.integers(
            0,
            EXPECTED_TRAIN,
            size=(n, BACKGROUND_DRAWS)
        )

        b_np = np.asarray(
            background[background_indices],
            dtype=np.float32
        )

        x = torch.tensor(
            x_np,
            dtype=torch.float32,
            device=DEVICE
        )

        b = torch.tensor(
            b_np,
            dtype=torch.float32,
            device=DEVICE
        )

        # Delta shape: [records, background draws, 39]
        delta = x[:, None, :] - b

        # Path starting phase and total phase change:
        # [records, background draws, 1024]
        start_phase = (
            b @ weights + offsets
        )

        phase_delta = delta @ weights

        # Analytic integral:
        # integral_0^1 sin(a + t*d) dt
        #
        # = sin(a + d/2) * sinc(d/(2*pi))
        #
        # torch.sinc(u) = sin(pi*u)/(pi*u).
        integrated_sine = (
            torch.sin(start_phase + phase_delta / 2.0)
            * torch.sinc(phase_delta / (2.0 * np.pi))
        )

        weighted_integral = (
            integrated_sine * coefficients
        )

        # Integrated gradient for each original feature.
        integrated_gradient = scale * torch.einsum(
            "nkj,ij->nki",
            weighted_integral,
            weights
        )

        # Attribution for each background path.
        path_attributions = (
            delta * integrated_gradient
        )

        # Expected attribution across background draws.
        shap_values = path_attributions.mean(dim=1)

        # ----------------------------------------------------
        # COMPLETENESS CHECK
        # ----------------------------------------------------

        with torch.no_grad():

            actual_scores = torch_model(x)

            background_scores = torch_model(
                b.reshape(
                    n * BACKGROUND_DRAWS,
                    FEATURE_COUNT
                )
            ).reshape(n, BACKGROUND_DRAWS)

            sampled_expected = background_scores.mean(dim=1)

            reconstructed = (
                sampled_expected + shap_values.sum(dim=1)
            )

            residual = actual_scores - reconstructed

            # Compare sampled background estimates with the
            # exact full-training reference.
            background_error = (
                sampled_expected - full_expected_value
            )

            residual_np = residual.cpu().numpy().astype(np.float64)

            background_error_np = (
                background_error.cpu().numpy().astype(np.float64)
            )

        # ----------------------------------------------------
        # SAVE INDIVIDUAL EXPLANATIONS
        # ----------------------------------------------------

        start = processed
        end = processed + n

        shap_np = (
            shap_values.detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        explanations[start:end] = shap_np

        total_abs += np.abs(shap_np).sum(
            axis=0,
            dtype=np.float64
        )

        total_signed += shap_np.sum(
            axis=0,
            dtype=np.float64
        )

        # ----------------------------------------------------
        # CATEGORY AGGREGATES
        # ----------------------------------------------------

        for category in np.unique(categories):

            mask = categories == category
            count = int(mask.sum())

            if category not in category_state:

                category_state[category] = [
                    0,
                    np.zeros(FEATURE_COUNT, dtype=np.float64),
                    np.zeros(FEATURE_COUNT, dtype=np.float64)
                ]

            state = category_state[category]

            state[0] += count

            state[1] += np.abs(shap_np[mask]).sum(
                axis=0,
                dtype=np.float64
            )

            state[2] += shap_np[mask].sum(
                axis=0,
                dtype=np.float64
            )

        # ----------------------------------------------------
        # UPDATE AUDIT METRICS
        # ----------------------------------------------------

        completeness_abs_sum += float(
            np.abs(residual_np).sum()
        )

        completeness_squared_sum += float(
            np.square(residual_np).sum()
        )

        completeness_max = max(
            completeness_max,
            float(np.abs(residual_np).max())
        )

        background_error_abs_sum += float(
            np.abs(background_error_np).sum()
        )

        background_error_squared_sum += float(
            np.square(background_error_np).sum()
        )

        background_error_max = max(
            background_error_max,
            float(np.abs(background_error_np).max())
        )

        processed = end

        del (
            frame, x_np, categories, b_np,
            x, b, delta, start_phase, phase_delta,
            integrated_sine, weighted_integral,
            integrated_gradient, path_attributions,
            shap_values, actual_scores,
            background_scores, sampled_expected,
            reconstructed, residual, background_error,
            residual_np, background_error_np, shap_np
        )

        # ----------------------------------------------------
        # CHECKPOINT
        # ----------------------------------------------------

        if (batch_number + 1) % CHECKPOINT_EVERY == 0:

            explanations.flush()

            save_state(
                CHECKPOINT_FILE,
                processed,
                batch_number + 1,
                total_abs,
                total_signed,
                category_state,
                completeness_abs_sum,
                completeness_squared_sum,
                completeness_max,
                background_error_abs_sum,
                background_error_squared_sum,
                background_error_max
            )

            print(
                f"Validation progress: "
                f"{processed:,}/{EXPECTED_VALIDATION:,} "
                f"({processed / EXPECTED_VALIDATION * 100:.2f}%)"
            )

    # --------------------------------------------------------
    # FINAL CHECKPOINT AND COVERAGE
    # --------------------------------------------------------

    explanations.flush()

    if processed != EXPECTED_VALIDATION:
        raise ValueError(
            f"Validation incomplete: {processed:,}/"
            f"{EXPECTED_VALIDATION:,}"
        )

    print("\n7. Creating final feature importance reports...")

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

    for category, state in category_state.items():

        count, abs_sum, signed_sum = state

        for i, feature in enumerate(FEATURES):

            category_rows.append({
                "Attack_Category": category,
                "Records": count,
                "Feature": feature,
                "Mean_Absolute_SHAP": abs_sum[i] / count,
                "Mean_Signed_SHAP": signed_sum[i] / count
            })

    category_df = pd.DataFrame(category_rows)

    category_df.to_csv(
        OUTPUT_DIR / "category_wise_feature_importance.csv",
        index=False
    )

    overall.to_csv(
        OUTPUT_DIR / "feature_ranking.csv",
        index=False
    )

    completeness_mae = (
        completeness_abs_sum / processed
    )

    completeness_rmse = np.sqrt(
        completeness_squared_sum / processed
    )

    background_mae = (
        background_error_abs_sum / processed
    )

    background_rmse = np.sqrt(
        background_error_squared_sum / processed
    )

    summary = {
        "experiment": "B",
        "model": "RFF-based Approximate One-Class SVM",
        "method": (
            "Analytically integrated expected gradients over "
            "random background draws"
        ),
        "device": str(DEVICE),
        "original_feature_count": FEATURE_COUNT,
        "rff_component_count": COMPONENTS,
        "training_background_records": EXPECTED_TRAIN,
        "validation_records_explained": processed,
        "validation_coverage_percent": (
            processed / EXPECTED_VALIDATION * 100
        ),
        "background_draws_per_record": BACKGROUND_DRAWS,
        "validation_sampling": False,
        "background_sampling": (
            "Random draws with replacement from the complete "
            "benign training population"
        ),
        "full_training_expected_anomaly_score": full_expected_value,
        "individual_explanation_matrix_saved": True,
        "individual_explanation_shape": [
            processed,
            FEATURE_COUNT
        ],
        "individual_explanation_dtype": "float32",
        "completeness_audit": {
            "mean_absolute_error": completeness_mae,
            "root_mean_squared_error": completeness_rmse,
            "maximum_absolute_error": completeness_max
        },
        "background_reference_approximation": {
            "mean_absolute_difference_from_full_reference": background_mae,
            "root_mean_squared_difference_from_full_reference": background_rmse,
            "maximum_absolute_difference_from_full_reference": (
                background_error_max
            )
        },
        "interpretation": (
            "Path integration is analytical for the cosine RFF "
            "model. The expectation over the full benign training "
            "population is approximated using ten background draws "
            "per validation record. These are not exhaustive exact "
            "Shapley values."
        ),
        "outputs": [
            "validation_shap_values.f32",
            "overall_feature_importance.csv",
            "category_wise_feature_importance.csv",
            "feature_ranking.csv",
            "analytic_shap_checkpoint.npz"
        ]
    }

    atomic_json(SUMMARY_FILE, summary)

    print("\n" + "=" * 70)
    print("ANALYTIC PATH SHAP COMPLETED")
    print("=" * 70)
    print(json.dumps(summary, indent=4))

    print("\nFeature ranking:")
    print(overall.to_string(index=False))

    print("\nOutput:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

