
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

PROJECT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT / "results/experiment_B/ocsvm_nu_tuning/"
    "best_approximate_ocsvm_model.joblib"
)

TRAIN_PATH = (
    PROJECT / "dataset/experiment_B/processed/train.parquet"
)

VALIDATION_PATH = (
    PROJECT / "dataset/experiment_B/processed/validation.parquet"
)

SHAP_DIR = (
    PROJECT / "results/experiment_B/"
    "ocsvm_gradient_shap_full_validation_v1"
)

OUTPUT_DIR = (
    PROJECT / "results/experiment_B/"
    "ocsvm_gradient_shap_audit_v1"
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
BATCH_SIZE = 10000

DEVICE = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)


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

        return -decision.reshape(-1)


def batches(path, columns):
    return pq.ParquetFile(path).iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns
    )


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "maximum": float(np.max(values))
    }


def main():
    print("=" * 70)
    print("EXPERIMENT B — GRADIENT SHAP COMPLETENESS AUDIT")
    print("=" * 70)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}\n"
            "No existing results were changed."
        )

    summary_path = SHAP_DIR / "gradient_shap_summary.json"
    shap_path = SHAP_DIR / "validation_shap_values.f32"

    for path in [
        MODEL_PATH, TRAIN_PATH, VALIDATION_PATH,
        summary_path, shap_path
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    with open(summary_path) as file:
        shap_summary = json.load(file)

    if shap_summary["validation_records_explained"] != EXPECTED_VALIDATION:
        raise ValueError("SHAP summary does not confirm full coverage.")

    expected_bytes = (
        EXPECTED_VALIDATION * FEATURE_COUNT * np.dtype(np.float32).itemsize
    )

    if shap_path.stat().st_size != expected_bytes:
        raise ValueError(
            f"SHAP file size mismatch. Expected {expected_bytes:,} bytes; "
            f"found {shap_path.stat().st_size:,} bytes."
        )

    OUTPUT_DIR.mkdir(parents=True)

    print("\n1. Loading saved model...")
    package = joblib.load(MODEL_PATH)
    rff = package["rff"]
    model = package["model"]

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
        weights, offsets, coefficients, model_offset
    )
    torch_model.eval()

    print("[PASS] Model loaded.")
    print("Device:", DEVICE)

    print("\n2. Calculating exact mean anomaly score of full training background...")

    background_score_sum = 0.0
    background_count = 0

    with torch.no_grad():
        for batch in batches(TRAIN_PATH, FEATURES + ["Label"]):
            frame = batch.to_pandas()

            if not (frame["Label"] == 0).all():
                raise ValueError("Training data is not entirely benign.")

            x = torch.tensor(
                frame[FEATURES].to_numpy(dtype=np.float32),
                dtype=torch.float32,
                device=DEVICE
            )

            scores = torch_model(x)

            background_score_sum += float(scores.sum().item())
            background_count += len(frame)

            print(
                f"Training reference: "
                f"{background_count:,}/{EXPECTED_TRAIN:,}"
            )

            del frame, x, scores

    if background_count != EXPECTED_TRAIN:
        raise ValueError("Training background count mismatch.")

    expected_value = background_score_sum / background_count

    print("[PASS] Full benign training reference calculated.")
    print("Expected anomaly score:", expected_value)

    print("\n3. Auditing every validation explanation...")

    shap_values = np.memmap(
        shap_path,
        dtype=np.float32,
        mode="r",
        shape=(EXPECTED_VALIDATION, FEATURE_COUNT)
    )

    total_records = 0
    finite_records = 0

    absolute_errors = []
    squared_error_sum = 0.0
    absolute_target_sum = 0.0

    category_state = {}

    with torch.no_grad():
        for batch in batches(
            VALIDATION_PATH,
            FEATURES + ["Attack_Category"]
        ):
            frame = batch.to_pandas()
            count = len(frame)

            start = total_records
            end = start + count

            current_shap = np.asarray(
                shap_values[start:end],
                dtype=np.float32
            )

            if current_shap.shape != (count, FEATURE_COUNT):
                raise ValueError("SHAP row alignment error.")

            finite_mask = np.isfinite(current_shap).all(axis=1)
            finite_records += int(finite_mask.sum())

            x = torch.tensor(
                frame[FEATURES].to_numpy(dtype=np.float32),
                dtype=torch.float32,
                device=DEVICE
            )

            actual_scores = (
                torch_model(x).cpu().numpy().astype(np.float64)
            )

            # SHAP completeness:
            # prediction = expected_value + sum(feature SHAP values)
            reconstructed_scores = (
                expected_value
                + current_shap.astype(np.float64).sum(axis=1)
            )

            errors = np.abs(
                actual_scores - reconstructed_scores
            )

            absolute_errors.append(errors)

            squared_error_sum += float(
                np.square(errors).sum()
            )

            absolute_target_sum += float(
                np.abs(actual_scores - expected_value).sum()
            )

            categories = frame["Attack_Category"].astype(str).to_numpy()

            for category in np.unique(categories):
                mask = categories == category

                if category not in category_state:
                    category_state[category] = {
                        "records": 0,
                        "error_sum": 0.0,
                        "error_squared_sum": 0.0,
                        "target_sum": 0.0
                    }

                state = category_state[category]
                state["records"] += int(mask.sum())
                state["error_sum"] += float(errors[mask].sum())
                state["error_squared_sum"] += float(
                    np.square(errors[mask]).sum()
                )
                state["target_sum"] += float(
                    np.abs(actual_scores[mask] - expected_value).sum()
                )

            total_records = end

            if total_records % 100000 < BATCH_SIZE:
                print(
                    f"Audit progress: "
                    f"{total_records:,}/{EXPECTED_VALIDATION:,} "
                    f"({total_records / EXPECTED_VALIDATION * 100:.2f}%)"
                )

            del frame, current_shap, x, actual_scores
            del reconstructed_scores, errors, categories

    if total_records != EXPECTED_VALIDATION:
        raise ValueError("Not all validation records were audited.")

    all_errors = np.concatenate(absolute_errors)

    mae = float(all_errors.mean())
    rmse = float(np.sqrt(squared_error_sum / total_records))

    mean_absolute_target = (
        absolute_target_sum / total_records
    )

    normalized_mae = (
        mae / mean_absolute_target
        if mean_absolute_target > 0 else None
    )

    print("\n4. Preparing category-wise audit...")

    category_rows = []

    for category, state in category_state.items():
        count = state["records"]
        category_mae = state["error_sum"] / count
        category_rmse = np.sqrt(
            state["error_squared_sum"] / count
        )
        category_target = state["target_sum"] / count

        category_rows.append({
            "Attack_Category": category,
            "Records": count,
            "Completeness_MAE": category_mae,
            "Completeness_RMSE": category_rmse,
            "Mean_Absolute_Model_Difference": category_target,
            "Normalized_Completeness_MAE": (
                category_mae / category_target
                if category_target > 0 else np.nan
            )
        })

    category_df = pd.DataFrame(category_rows).sort_values(
        "Completeness_MAE",
        ascending=False
    )

    category_df.to_csv(
        OUTPUT_DIR / "category_completeness_audit.csv",
        index=False
    )

    finite_passed = finite_records == EXPECTED_VALIDATION

    result = {
        "model": "RFF-based Approximate One-Class SVM",
        "method": "Monte Carlo Gradient SHAP",
        "device": str(DEVICE),
        "training_background_records": background_count,
        "validation_records_audited": total_records,
        "finite_explanation_records": finite_records,
        "all_explanations_finite": finite_passed,
        "expected_anomaly_score": expected_value,
        "completeness": {
            "mean_absolute_error": mae,
            "root_mean_squared_error": rmse,
            "mean_absolute_model_difference": mean_absolute_target,
            "normalized_mean_absolute_error": normalized_mae,
            "absolute_error_distribution": describe(all_errors)
        },
        "attack_categories_audited": len(category_state),
        "background_draws_per_record": shap_summary[
            "background_draws_per_record"
        ],
        "validation_sampling": False,
        "interpretation": (
            "Completeness error measures the difference between "
            "the model's anomaly score and the reconstructed score "
            "from the expected background output plus summed SHAP "
            "values. Gradient SHAP is an approximation, so exact "
            "completeness is not guaranteed."
        )
    }

    with open(
        OUTPUT_DIR / "completeness_audit_summary.json",
        "w"
    ) as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 70)
    print("GRADIENT SHAP AUDIT COMPLETED")
    print("=" * 70)
    print(json.dumps(result, indent=4))

    print("\nCategories with highest completeness error:")
    print(category_df.head(10).to_string(index=False))

    print("\nOutput:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

