
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_DIR
    / "results/experiment_B/ocsvm_nu_tuning/"
    / "best_approximate_ocsvm_model.joblib"
)

TRAIN_PATH = (
    PROJECT_DIR / "dataset/experiment_B/processed/train.parquet"
)
VALIDATION_PATH = (
    PROJECT_DIR / "dataset/experiment_B/processed/validation.parquet"
)
TEST_PATH = (
    PROJECT_DIR / "dataset/experiment_B/processed/test.parquet"
)

OUTPUT_DIR = (
    PROJECT_DIR / "results/experiment_B/"
    / "ocsvm_shap_preflight"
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

EXPECTED_ROWS = {
    "train": 769553,
    "validation": 23001190,
    "test": 23005957,
}

def check(condition, message):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    return bool(condition)

def main():
    print("=" * 65)
    print("EXPERIMENT B — OCSVM SHAP PREFLIGHT")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "No files were changed. Choose a new output folder."
        )

    OUTPUT_DIR.mkdir(parents=True)

    checks = []

    print("\n1. SOFTWARE")
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("SHAP:", shap.__version__)

    print("\n2. REQUIRED FILES")
    required_paths = {
        "Saved OCSVM model": MODEL_PATH,
        "Training dataset": TRAIN_PATH,
        "Validation dataset": VALIDATION_PATH,
        "Test dataset": TEST_PATH,
    }

    for name, path in required_paths.items():
        checks.append(check(path.is_file(), f"{name}: {path}"))

    if not all(checks):
        raise FileNotFoundError(
            "One or more required files are missing. "
            "Resolve the missing files before continuing."
        )

    print("\n3. SAVED MODEL")
    package = joblib.load(MODEL_PATH)

    checks.append(
        check(
            isinstance(package, dict)
            and "rff" in package
            and "model" in package,
            "Model package contains RFF transformer and SGD model"
        )
    )

    rff = package["rff"]
    model = package["model"]

    checks.append(
        check(
            getattr(rff, "n_features_in_", None) == len(FEATURES),
            "RFF transformer expects 39 input features"
        )
    )

    checks.append(
        check(
            getattr(rff, "n_components", None) == 1024,
            "RFF dimension is 1024"
        )
    )

    checks.append(
        check(
            getattr(model, "nu", None) == 0.01,
            "OCSVM nu is 0.01"
        )
    )

    checks.append(
        check(
            hasattr(model, "decision_function"),
            "Saved model supports decision_function"
        )
    )

    print("\n4. DATASET STRUCTURE")

    dataset_information = {}

    for split, path in [
        ("train", TRAIN_PATH),
        ("validation", VALIDATION_PATH),
        ("test", TEST_PATH),
    ]:
        print(f"\nChecking {split} dataset...")
        frame = pd.read_parquet(path)

        missing_features = [
            feature for feature in FEATURES
            if feature not in frame.columns
        ]

        row_count = len(frame)

        dataset_information[split] = {
            "records": int(row_count),
            "expected_records": EXPECTED_ROWS[split],
            "feature_count": len(FEATURES),
            "missing_features": missing_features,
            "columns": list(frame.columns),
        }

        checks.append(
            check(
                row_count == EXPECTED_ROWS[split],
                f"{split}: expected {EXPECTED_ROWS[split]:,}; "
                f"found {row_count:,}"
            )
        )

        checks.append(
            check(
                len(missing_features) == 0,
                f"{split}: all 39 features are present"
            )
        )

        if split == "train":
            checks.append(
                check(
                    "Label" in frame.columns
                    and "Attack_Category" in frame.columns,
                    "Training labels and categories are present"
                )
            )

            if "Label" in frame.columns:
                checks.append(
                    check(
                        bool((frame["Label"] == 0).all()),
                        "Training data contains only benign records"
                    )
                )

        del frame

    print("\n5. MODEL CONFIGURATION")

    configuration = {
        "model_type": "RFF-based approximate One-Class SVM",
        "rff_components": int(rff.n_components),
        "gamma": float(rff.gamma),
        "nu": float(model.nu),
        "feature_count": len(FEATURES),
        "feature_names": FEATURES,
        "training_records": EXPECTED_ROWS["train"],
        "validation_records": EXPECTED_ROWS["validation"],
        "test_records": EXPECTED_ROWS["test"],
        "sampling": False,
        "planned_explanation_scope": "All validation records",
        "test_usage": (
            "Reserved for final explanation after feature-selection "
            "decisions are fixed"
        ),
    }

    with open(
        OUTPUT_DIR / "preflight_configuration.json",
        "w"
    ) as file:
        json.dump(configuration, file, indent=4)

    with open(
        OUTPUT_DIR / "dataset_verification.json",
        "w"
    ) as file:
        json.dump(dataset_information, file, indent=4)

    passed = sum(checks)
    failed = len(checks) - passed

    summary = {
        "checks_passed": int(passed),
        "checks_failed": int(failed),
        "ready_to_continue": failed == 0,
        "model": "Approximate OCSVM",
        "features": len(FEATURES),
        "validation_records": EXPECTED_ROWS["validation"],
        "test_records": EXPECTED_ROWS["test"],
        "explanation_sampling": False,
    }

    with open(
        OUTPUT_DIR / "preflight_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("PREFLIGHT SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=4))

    if failed:
        print("\nPreflight failed. Do not start SHAP yet.")
        raise SystemExit(1)

    print("\nPreflight passed.")
    print("No model training or dataset modification was performed.")
    print("Output:", OUTPUT_DIR)

if __name__ == "__main__":
    main()

