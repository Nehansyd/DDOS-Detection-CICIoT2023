
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import shap
import sklearn

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_DIR
    / "results/experiment_B/ocsvm_nu_tuning/"
    / "best_approximate_ocsvm_model.joblib"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results/experiment_B/ocsvm_shap_backend_check"
)

FEATURE_COUNT = 39
EXPECTED_RFF_COMPONENTS = 1024

def main():
    print("=" * 65)
    print("OCSVM SHAP BACKEND CHECK")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "No existing results were changed."
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("\n1. Checking PyTorch...")
    try:
        import torch
        torch_available = True
        torch_version = torch.__version__
        print("[PASS] PyTorch:", torch_version)
    except ImportError:
        torch_available = False
        torch_version = None
        print("[FAIL] PyTorch is not installed.")

    print("\n2. Checking saved model...")
    package = joblib.load(MODEL_PATH)

    if not isinstance(package, dict):
        raise TypeError("Saved model package is not a dictionary.")

    if "rff" not in package or "model" not in package:
        raise KeyError("Saved package must contain rff and model.")

    rff = package["rff"]
    model = package["model"]

    checks = {
        "RFF input feature count": (
            getattr(rff, "n_features_in_", None) == FEATURE_COUNT
        ),
        "RFF component count": (
            getattr(rff, "n_components", None)
            == EXPECTED_RFF_COMPONENTS
        ),
        "RFF random weights available": (
            hasattr(rff, "random_weights_")
        ),
        "RFF random offsets available": (
            hasattr(rff, "random_offset_")
        ),
        "OCSVM coefficient available": (
            hasattr(model, "coef_")
        ),
        "OCSVM intercept available": (
            hasattr(model, "intercept_")
        ),
        "OCSVM decision function available": (
            hasattr(model, "decision_function")
        ),
    }

    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    weights_shape = (
        list(rff.random_weights_.shape)
        if hasattr(rff, "random_weights_") else None
    )

    offsets_shape = (
        list(rff.random_offset_.shape)
        if hasattr(rff, "random_offset_") else None
    )

    coefficients_shape = (
        list(model.coef_.shape)
        if hasattr(model, "coef_") else None
    )

    print("\n3. Model transformation details")
    print("RFF weights shape:", weights_shape)
    print("RFF offsets shape:", offsets_shape)
    print("OCSVM coefficients shape:", coefficients_shape)
    print("RFF gamma:", getattr(rff, "gamma", None))
    print("RFF components:", getattr(rff, "n_components", None))
    print("OCSVM nu:", getattr(model, "nu", None))

    checks_passed = sum(checks.values())
    checks_failed = len(checks) - checks_passed

    ready = (
        torch_available
        and checks_failed == 0
    )

    summary = {
        "pytorch_available": torch_available,
        "pytorch_version": torch_version,
        "shap_version": shap.__version__,
        "sklearn_version": sklearn.__version__,
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "rff_weights_shape": weights_shape,
        "rff_offsets_shape": offsets_shape,
        "ocsvm_coefficients_shape": coefficients_shape,
        "ready_for_differentiable_shap_validation": ready,
        "explanation_features": FEATURE_COUNT,
        "planned_explanation_records": 23001190,
        "random_explanation_sampling": False,
    }

    OUTPUT_DIR.mkdir(parents=True)

    with open(
        OUTPUT_DIR / "backend_check_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("BACKEND CHECK SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=4))

    if not ready:
        print(
            "\nBackend is not ready. Do not start SHAP calculations."
        )
        raise SystemExit(1)

    print("\nBackend check passed.")
    print("No training, dataset changes or SHAP calculations performed.")

if __name__ == "__main__":
    main()

