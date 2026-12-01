
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

SOURCE = (
    PROJECT / "results/experiment_B/"
    "ocsvm_rff_shap_full_validation_v1"
)

OUTPUT = (
    PROJECT / "results/experiment_B/"
    "ocsvm_rff_shap_full_validation_corrected_v2"
)

def main():
    print("=" * 65)
    print("OCSVM RFF-SHAP SIGN CORRECTION")
    print("=" * 65)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}\n"
            "No existing results were changed."
        )

    required = [
        SOURCE / "shap_summary.json",
        SOURCE / "overall_rff_shap_importance.csv",
        SOURCE / "category_wise_rff_shap_importance.csv",
        SOURCE / "top_50_rff_components.csv",
        SOURCE / "background_mean_rff.npy",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("\n1. Reading completed full-data results...")
    with open(SOURCE / "shap_summary.json") as file:
        summary = json.load(file)

    if summary["validation_records_explained"] != 23001190:
        raise ValueError("Full validation coverage was not confirmed.")

    if summary["training_reference_records"] != 769553:
        raise ValueError("Complete training reference was not confirmed.")

    overall = pd.read_csv(
        SOURCE / "overall_rff_shap_importance.csv"
    )
    category = pd.read_csv(
        SOURCE / "category_wise_rff_shap_importance.csv"
    )

    print("[PASS] Full validation coverage confirmed.")
    print("[PASS] Complete benign training reference confirmed.")

    print("\n2. Correcting signed SHAP contributions...")

    # The model output being explained is the anomaly score:
    # anomaly_score = -decision_function.
    #
    # Therefore all signed SHAP contributions must be negated.
    # Absolute importance and importance rankings remain unchanged.

    overall["Mean_Signed_SHAP"] *= -1
    category["Mean_Signed_SHAP"] *= -1

    print("[PASS] Overall signed contributions corrected.")
    print("[PASS] Category signed contributions corrected.")

    print("\n3. Correcting SHAP base value...")

    original_base = float(summary["shap_base_value"])
    corrected_base = -original_base

    summary["shap_base_value_original_v1"] = original_base
    summary["shap_base_value"] = corrected_base

    summary["sign_convention"] = (
        "Higher output means more anomalous. "
        "SHAP values explain negative decision_function."
    )

    summary["sign_correction"] = (
        "Signed SHAP contributions and base value were negated "
        "to match the anomaly-score output. Mean absolute SHAP "
        "values and importance rankings are unchanged."
    )

    summary["corrected_from"] = str(SOURCE)
    summary["output_version"] = "corrected_v2"

    OUTPUT.mkdir(parents=True)

    overall.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).to_csv(
        OUTPUT / "overall_rff_shap_importance.csv",
        index=False
    )

    category.to_csv(
        OUTPUT / "category_wise_rff_shap_importance.csv",
        index=False
    )

    overall.head(50).to_csv(
        OUTPUT / "top_50_rff_components.csv",
        index=False
    )

    shutil.copy2(
        SOURCE / "background_mean_rff.npy",
        OUTPUT / "background_mean_rff.npy"
    )

    summary["outputs"] = [
        "background_mean_rff.npy",
        "overall_rff_shap_importance.csv",
        "category_wise_rff_shap_importance.csv",
        "top_50_rff_components.csv",
        "shap_summary.json"
    ]

    with open(OUTPUT / "shap_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\n4. Verifying corrected results...")

    corrected = pd.read_csv(
        OUTPUT / "overall_rff_shap_importance.csv"
    )

    if not np.allclose(
        corrected["Mean_Absolute_SHAP"],
        pd.read_csv(
            SOURCE / "overall_rff_shap_importance.csv"
        )["Mean_Absolute_SHAP"]
    ):
        raise ValueError("Absolute SHAP importance unexpectedly changed.")

    if not np.allclose(
        corrected["Mean_Signed_SHAP"],
        -pd.read_csv(
            SOURCE / "overall_rff_shap_importance.csv"
        )["Mean_Signed_SHAP"]
    ):
        raise ValueError("Signed SHAP correction verification failed.")

    print("[PASS] Absolute importance unchanged.")
    print("[PASS] Signed contributions corrected.")
    print("[PASS] Original results preserved.")

    print("\n" + "=" * 65)
    print("CORRECTED SHAP OUTPUT READY")
    print("=" * 65)
    print("Original base value:", original_base)
    print("Corrected base value:", corrected_base)
    print("Validation records:", summary["validation_records_explained"])
    print("Output:", OUTPUT)

    print("\nTop 10 components:")
    print(corrected.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

