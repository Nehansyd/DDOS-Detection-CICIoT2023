
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn

PROJECT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT / "results/experiment_B/ocsvm_nu_tuning/"
    "best_approximate_ocsvm_model.joblib"
)

TEST_PATH = (
    PROJECT / "dataset/experiment_B/processed/test.parquet"
)

SCORE_PATH = (
    PROJECT / "results/experiment_B/ocsvm_final_test/"
    "test_ocsvm_scores.parquet"
)

OUTPUT_DIR = (
    PROJECT / "results/experiment_B/"
    "ocsvm_torch_validation"
)

BATCH_SIZE = 10000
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


class DifferentiableOCSVM(nn.Module):
    def __init__(self, weights, offsets, coefficients, model_offset):
        super().__init__()

        self.register_buffer(
            "random_weights",
            torch.tensor(weights, dtype=torch.float64)
        )

        self.register_buffer(
            "random_offsets",
            torch.tensor(offsets, dtype=torch.float64)
        )

        self.register_buffer(
            "coefficients",
            torch.tensor(coefficients, dtype=torch.float64)
        )

        self.register_buffer(
            "model_offset",
            torch.tensor(model_offset, dtype=torch.float64)
        )

        self.scale = np.sqrt(2.0 / len(offsets))

    def forward(self, x):
        projection = x @ self.random_weights
        projection = projection + self.random_offsets

        transformed = torch.cos(projection) * self.scale

        decision = (
            transformed @ self.coefficients
            - self.model_offset
        )

        # Higher output means more anomalous.
        return -decision.reshape(-1, 1)


def read_first_batch(path, columns, batch_size):
    parquet_file = pq.ParquetFile(path)

    batches = parquet_file.iter_batches(
        batch_size=batch_size,
        columns=columns
    )

    try:
        batch = next(batches)
    except StopIteration:
        raise ValueError(f"No records found in {path}")

    return batch.to_pandas()


def main():
    print("=" * 65)
    print("EXPERIMENT B — DIFFERENTIABLE OCSVM VALIDATION")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}\n"
            "No existing results were changed."
        )

    for path in [MODEL_PATH, TEST_PATH, SCORE_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")

    print("\n1. Loading saved model...")
    package = joblib.load(MODEL_PATH)

    rff = package["rff"]
    model = package["model"]

    weights = rff.random_weights_
    offsets = rff.random_offset_
    coefficients = model.coef_.reshape(-1)
    model_offset = float(np.asarray(model.offset_).reshape(-1)[0])

    if weights.shape != (39, 1024):
        raise ValueError(f"Unexpected RFF weights shape: {weights.shape}")

    if offsets.shape != (1024,):
        raise ValueError(f"Unexpected RFF offsets shape: {offsets.shape}")

    if coefficients.shape != (1024,):
        raise ValueError(
            f"Unexpected coefficient shape: {coefficients.shape}"
        )

    print("[PASS] Saved model parameters loaded.")
    print("RFF weights:", weights.shape)
    print("RFF offsets:", offsets.shape)
    print("OCSVM coefficients:", coefficients.shape)
    print("OCSVM offset:", model_offset)

    print("\n2. Loading first test batch...")
    test_frame = read_first_batch(
        TEST_PATH,
        FEATURES,
        BATCH_SIZE
    )

    score_schema = pq.ParquetFile(SCORE_PATH).schema.names

    possible_score_columns = [
        "Anomaly_Score",
        "OCSVM_Score",
        "Score"
    ]

    score_column = next(
        (
            column for column in possible_score_columns
            if column in score_schema
        ),
        None
    )

    if score_column is None:
        raise ValueError(
            "Could not identify the anomaly score column. "
            f"Available columns: {score_schema}"
        )

    score_frame = read_first_batch(
        SCORE_PATH,
        [score_column],
        BATCH_SIZE
    )

    if len(test_frame) != len(score_frame):
        raise ValueError(
            "Test batch and saved score batch have different row counts."
        )

    X = test_frame[FEATURES].to_numpy(dtype=np.float64)
    saved_scores = score_frame[score_column].to_numpy(
        dtype=np.float64
    )

    print("Records checked:", len(X))
    print("Features checked:", X.shape[1])
    print("Saved score column:", score_column)

    print("\n3. Checking original scikit-learn model...")
    original_decision = model.decision_function(
        rff.transform(X)
    ).reshape(-1)

    original_scores = -original_decision

    sklearn_saved_diff = np.abs(
        original_scores - saved_scores
    )

    sklearn_max_abs = float(sklearn_saved_diff.max())
    sklearn_mean_abs = float(sklearn_saved_diff.mean())

    print("Maximum absolute difference:", sklearn_max_abs)
    print("Mean absolute difference:", sklearn_mean_abs)

    print("\n4. Checking PyTorch CPU implementation...")
    torch_model = DifferentiableOCSVM(
        weights,
        offsets,
        coefficients,
        model_offset
    )

    torch_model.eval()

    with torch.no_grad():
        cpu_scores = (
            torch_model(torch.from_numpy(X))
            .cpu()
            .numpy()
            .reshape(-1)
        )

    cpu_diff = np.abs(cpu_scores - original_scores)

    cpu_max_abs = float(cpu_diff.max())
    cpu_mean_abs = float(cpu_diff.mean())
    cpu_max_relative = float(
        np.max(
            cpu_diff / np.maximum(np.abs(original_scores), 1e-12)
        )
    )

    print("Maximum absolute difference:", cpu_max_abs)
    print("Mean absolute difference:", cpu_mean_abs)
    print("Maximum relative difference:", cpu_max_relative)

    print("\n5. Checking Apple MPS implementation...")
    mps_available = torch.backends.mps.is_available()

    mps_max_abs = None
    mps_mean_abs = None
    mps_max_relative = None

    if mps_available:
        mps_model = DifferentiableOCSVM(
            weights,
            offsets,
            coefficients,
            model_offset
        ).to(device="mps", dtype=torch.float32)

        X_mps = torch.tensor(
            X,
            dtype=torch.float32,
            device="mps"
        )

        with torch.no_grad():
            mps_scores = (
                mps_model(X_mps)
                .cpu()
                .numpy()
                .reshape(-1)
            )

        mps_diff = np.abs(
            mps_scores - original_scores
        )

        mps_max_abs = float(mps_diff.max())
        mps_mean_abs = float(mps_diff.mean())
        mps_max_relative = float(
            np.max(
                mps_diff
                / np.maximum(np.abs(original_scores), 1e-12)
            )
        )

        print("Maximum absolute difference:", mps_max_abs)
        print("Mean absolute difference:", mps_mean_abs)
        print("Maximum relative difference:", mps_max_relative)
    else:
        print("[INFO] MPS is unavailable. CPU validation completed.")

    cpu_passed = np.allclose(
        cpu_scores,
        original_scores,
        rtol=1e-8,
        atol=1e-9
    )

    sklearn_passed = np.allclose(
        original_scores,
        saved_scores,
        rtol=1e-8,
        atol=1e-9
    )

    # MPS uses float32, so it has a looser numerical tolerance.
    mps_passed = (
        mps_available
        and np.allclose(
            mps_scores,
            original_scores,
            rtol=2e-4,
            atol=2e-5
        )
    ) if mps_available else None

    summary = {
        "records_checked": int(len(X)),
        "features": int(X.shape[1]),
        "sklearn_vs_saved_scores_passed": bool(sklearn_passed),
        "torch_cpu_vs_sklearn_passed": bool(cpu_passed),
        "mps_available": bool(mps_available),
        "torch_mps_vs_sklearn_passed": mps_passed,
        "sklearn_max_absolute_difference": sklearn_max_abs,
        "sklearn_mean_absolute_difference": sklearn_mean_abs,
        "torch_cpu_max_absolute_difference": cpu_max_abs,
        "torch_cpu_mean_absolute_difference": cpu_mean_abs,
        "torch_cpu_max_relative_difference": cpu_max_relative,
        "torch_mps_max_absolute_difference": mps_max_abs,
        "torch_mps_mean_absolute_difference": mps_mean_abs,
        "torch_mps_max_relative_difference": mps_max_relative,
        "differentiable_model_validated": bool(
            sklearn_passed and cpu_passed
        ),
    }

    OUTPUT_DIR.mkdir(parents=True)

    with open(
        OUTPUT_DIR / "torch_validation_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    comparison = pd.DataFrame({
        "Saved_Anomaly_Score": saved_scores,
        "Sklearn_Anomaly_Score": original_scores,
        "Torch_CPU_Anomaly_Score": cpu_scores,
        "CPU_Absolute_Difference": cpu_diff,
    })

    if mps_available:
        comparison["Torch_MPS_Anomaly_Score"] = mps_scores
        comparison["MPS_Absolute_Difference"] = mps_diff

    comparison.to_csv(
        OUTPUT_DIR / "torch_validation_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=4))

    if not (sklearn_passed and cpu_passed):
        raise SystemExit(
            "Validation failed. Do not proceed to SHAP."
        )

    print("\n[PASS] Differentiable OCSVM matches the saved model.")
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

