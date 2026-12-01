
from pathlib import Path
import json
import os

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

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
    / "ocsvm_rff_shap_full_validation_v1"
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
BATCH_SIZE = 10000
EXPECTED_COMPONENTS = 1024

DEVICE = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

def atomic_save_npz(path, **arrays):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        np.savez_compressed(file, **arrays)
    os.replace(temporary, path)

def atomic_save_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as file:
        json.dump(data, file, indent=4)
    os.replace(temporary, path)

def make_batches(path, columns):
    parquet = pq.ParquetFile(path)
    return parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns
    )

def main():
    print("=" * 70)
    print("EXPERIMENT B — FULL VALIDATION RFF-SPACE SHAP")
    print("=" * 70)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(TRAIN_PATH)
    if not VALIDATION_PATH.is_file():
        raise FileNotFoundError(VALIDATION_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_file = OUTPUT_DIR / "shap_summary.json"
    if final_file.exists():
        raise FileExistsError(
            "A completed result already exists. "
            "Do not overwrite it. Use a new output folder for a new run."
        )

    reference_path = OUTPUT_DIR / "background_mean_rff.npy"
    checkpoint_path = OUTPUT_DIR / "validation_checkpoint.npz"

    print("\n1. Loading saved OCSVM model...")
    package = joblib.load(MODEL_PATH)
    rff = package["rff"]
    model = package["model"]

    if rff.n_features_in_ != len(FEATURES):
        raise ValueError("Unexpected original feature count.")
    if rff.n_components != EXPECTED_COMPONENTS:
        raise ValueError("Unexpected RFF component count.")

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
    model_offset = float(np.asarray(model.offset_).reshape(-1)[0])

    scale = np.sqrt(2.0 / EXPECTED_COMPONENTS)

    print("[PASS] Model loaded.")
    print("Device:", DEVICE)
    print("Original features:", len(FEATURES))
    print("RFF components:", EXPECTED_COMPONENTS)
    print("Batch size:", BATCH_SIZE)

    def transform_features(frame):
        x = torch.as_tensor(
            frame[FEATURES].to_numpy(dtype=np.float32),
            dtype=torch.float32,
            device=DEVICE
        )
        return scale * torch.cos(x @ weights + offsets)

    print("\n2. Calculating full benign training reference...")

    if reference_path.exists():
        background_mean = np.load(reference_path)
        if background_mean.shape != (EXPECTED_COMPONENTS,):
            raise ValueError("Saved background reference has wrong shape.")
        print("[PASS] Existing complete reference reused.")
    else:
        background_sum = np.zeros(
            EXPECTED_COMPONENTS,
            dtype=np.float64
        )
        background_count = 0

        for batch_number, batch in enumerate(
            make_batches(TRAIN_PATH, FEATURES + ["Label"]), start=1
        ):
            frame = batch.to_pandas()

            if not (frame["Label"] == 0).all():
                raise ValueError(
                    "Training data contains non-benign records."
                )

            transformed = transform_features(frame)
            batch_sum = transformed.sum(dim=0).cpu().numpy()

            background_sum += batch_sum.astype(np.float64)
            background_count += len(frame)

            print(
                f"Training reference: "
                f"{background_count:,}/{EXPECTED_TRAIN:,} records"
            )

            del frame, transformed, batch_sum

        if background_count != EXPECTED_TRAIN:
            raise ValueError(
                f"Expected {EXPECTED_TRAIN:,} training records, "
                f"processed {background_count:,}."
            )

        background_mean = background_sum / background_count
        np.save(reference_path, background_mean)

        print("[PASS] Complete training reference calculated.")

    background_tensor = torch.tensor(
        background_mean,
        dtype=torch.float32,
        device=DEVICE
    )

    base_value = float(
        torch.dot(background_tensor, coefficients).item()
        - model_offset
    )

    print("Reference records:", f"{EXPECTED_TRAIN:,}")
    print("SHAP base value:", base_value)

    print("\n3. Starting full validation explanations...")

    total_abs = np.zeros(EXPECTED_COMPONENTS, dtype=np.float64)
    total_signed = np.zeros(EXPECTED_COMPONENTS, dtype=np.float64)
    processed_records = 0
    completed_batches = 0
    category_state = {}

    if checkpoint_path.exists():
        saved = np.load(checkpoint_path, allow_pickle=False)

        total_abs = saved["total_abs"]
        total_signed = saved["total_signed"]
        processed_records = int(saved["processed_records"])
        completed_batches = int(saved["completed_batches"])

        names = saved["category_names"].tolist()
        counts = saved["category_counts"]
        abs_values = saved["category_abs"]
        signed_values = saved["category_signed"]

        for i, name in enumerate(names):
            category_state[str(name)] = [
                int(counts[i]),
                abs_values[i].copy(),
                signed_values[i].copy()
            ]

        print(
            f"[RESUME] Continuing after "
            f"{processed_records:,} validation records."
        )

    validation_columns = FEATURES + ["Attack_Category"]

    for batch_number, batch in enumerate(
        make_batches(VALIDATION_PATH, validation_columns), start=1
    ):
        frame = batch.to_pandas()
        batch_rows = len(frame)

        if processed_records >= EXPECTED_VALIDATION:
            break

        # Resume safely by skipping previously completed rows.
        if processed_records > 0 and (
            batch_number <= completed_batches
        ):
            del frame
            continue

        transformed = transform_features(frame)

        # Exact analytical SHAP for the linear RFF-space model.
        shap_values = (
            transformed - background_tensor
        ) * coefficients

        abs_values = (
            shap_values.abs().sum(dim=0).cpu().numpy()
        )
        signed_values = (
            shap_values.sum(dim=0).cpu().numpy()
        )

        total_abs += abs_values.astype(np.float64)
        total_signed += signed_values.astype(np.float64)

        categories = frame["Attack_Category"].astype(str).to_numpy()
        category_codes, category_names = pd.factorize(categories)

        for code, name in enumerate(category_names):
            mask = category_codes == code
            count = int(mask.sum())

            category_abs = (
                shap_values[torch.as_tensor(
                    mask, dtype=torch.bool, device=DEVICE
                )]
                .abs()
                .sum(dim=0)
                .cpu()
                .numpy()
            )

            category_signed = (
                shap_values[torch.as_tensor(
                    mask, dtype=torch.bool, device=DEVICE
                )]
                .sum(dim=0)
                .cpu()
                .numpy()
            )

            if name not in category_state:
                category_state[name] = [
                    0,
                    np.zeros(EXPECTED_COMPONENTS, dtype=np.float64),
                    np.zeros(EXPECTED_COMPONENTS, dtype=np.float64)
                ]

            category_state[name][0] += count
            category_state[name][1] += category_abs.astype(np.float64)
            category_state[name][2] += category_signed.astype(np.float64)

        processed_records += batch_rows
        completed_batches = batch_number

        names = list(category_state.keys())
        counts = np.array(
            [category_state[n][0] for n in names],
            dtype=np.int64
        )
        category_abs = np.stack(
            [category_state[n][1] for n in names]
        ) if names else np.empty(
            (0, EXPECTED_COMPONENTS), dtype=np.float64
        )
        category_signed = np.stack(
            [category_state[n][2] for n in names]
        ) if names else np.empty(
            (0, EXPECTED_COMPONENTS), dtype=np.float64
        )

        atomic_save_npz(
            checkpoint_path,
            total_abs=total_abs,
            total_signed=total_signed,
            processed_records=np.array(processed_records),
            completed_batches=np.array(completed_batches),
            category_names=np.array(names, dtype=str),
            category_counts=counts,
            category_abs=category_abs,
            category_signed=category_signed
        )

        print(
            f"Validation progress: "
            f"{processed_records:,}/{EXPECTED_VALIDATION:,} "
            f"({processed_records / EXPECTED_VALIDATION * 100:.2f}%)"
        )

        del frame, transformed, shap_values
        del abs_values, signed_values, categories, category_codes

    if processed_records != EXPECTED_VALIDATION:
        raise ValueError(
            f"Validation incomplete: {processed_records:,}/"
            f"{EXPECTED_VALIDATION:,} records."
        )

    print("\n4. Creating SHAP importance reports...")

    component_names = [
        f"RFF_Component_{i + 1:04d}"
        for i in range(EXPECTED_COMPONENTS)
    ]

    overall = pd.DataFrame({
        "RFF_Component": component_names,
        "Mean_Absolute_SHAP": total_abs / processed_records,
        "Mean_Signed_SHAP": total_signed / processed_records
    })

    overall["Absolute_Importance_Rank"] = (
        overall["Mean_Absolute_SHAP"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    overall.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).to_csv(
        OUTPUT_DIR / "overall_rff_shap_importance.csv",
        index=False
    )

    category_rows = []

    for name, state in category_state.items():
        count, abs_sum, signed_sum = state

        for index, component in enumerate(component_names):
            category_rows.append({
                "Attack_Category": name,
                "Records": count,
                "RFF_Component": component,
                "Mean_Absolute_SHAP": abs_sum[index] / count,
                "Mean_Signed_SHAP": signed_sum[index] / count
            })

    pd.DataFrame(category_rows).to_csv(
        OUTPUT_DIR / "category_wise_rff_shap_importance.csv",
        index=False
    )

    top_components = overall.head(50)
    top_components.to_csv(
        OUTPUT_DIR / "top_50_rff_components.csv",
        index=False
    )

    summary = {
        "experiment": "B",
        "model": "RFF-based Approximate One-Class SVM",
        "explanation_method": (
            "Analytical interventional SHAP for a linear model "
            "in the RFF-transformed feature space"
        ),
        "device": str(DEVICE),
        "original_feature_count": len(FEATURES),
        "rff_component_count": EXPECTED_COMPONENTS,
        "training_reference_records": EXPECTED_TRAIN,
        "validation_records_explained": processed_records,
        "validation_coverage_percent": (
            processed_records / EXPECTED_VALIDATION * 100
        ),
        "random_sampling": False,
        "background_reference": (
            "Mean of RFF representations of all benign training records"
        ),
        "shap_base_value": base_value,
        "individual_explanation_matrix_saved": False,
        "outputs": [
            "background_mean_rff.npy",
            "overall_rff_shap_importance.csv",
            "category_wise_rff_shap_importance.csv",
            "top_50_rff_components.csv",
            "validation_checkpoint.npz"
        ],
        "interpretation_warning": (
            "RFF components are transformed dimensions, not original "
            "network features. Do not label them as the original 39 "
            "network features."
        )
    }

    atomic_save_json(final_file, summary)

    print("\n" + "=" * 70)
    print("FULL VALIDATION RFF-SHAP COMPLETED")
    print("=" * 70)
    print(json.dumps(summary, indent=4))
    print("\nTop 10 RFF components:")
    print(top_components.head(10).to_string(index=False))
    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

