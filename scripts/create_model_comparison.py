
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "model_comparison"

MODELS = {
    "Isolation Forest": {
        "A": "experiment_A/isolation_forest_final_test",
        "B": "experiment_B/isolation_forest_final_test",
        "A_JSON": "isolation_forest_final_metrics.json",
        "B_JSON": "isolation_forest_final_metrics.json",
    },
    "Approximate LOF": {
        "A": "experiment_A/lof_final_test",
        "B": "experiment_B/lof_final_test",
        "A_JSON": "lof_final_metrics.json",
        "B_JSON": "lof_final_metrics.json",
    },
    "Approximate OCSVM": {
        "A": "experiment_A/ocsvm_final_test",
        "B": "experiment_B/ocsvm_final_test",
        "A_JSON": "ocsvm_final_metrics.json",
        "B_JSON": "ocsvm_final_metrics.json",
    },
}

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "FPR",
    "ROC_AUC",
    "PR_AUC",
]

ALIASES = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "detection_rate": "Recall",
    "f1": "F1_Score",
    "f1_score": "F1_Score",
    "f1score": "F1_Score",
    "fpr": "FPR",
    "roc_auc": "ROC_AUC",
    "rocauc": "ROC_AUC",
    "pr_auc": "PR_AUC",
    "prauc": "PR_AUC",
    "average_precision": "PR_AUC",
    "training_time_seconds": "Training_Time_Seconds",
    "validation_time_seconds": "Validation_Time_Seconds",
    "elapsed_time_seconds": "Elapsed_Time_Seconds",
    "total_time_seconds": "Total_Time_Seconds",
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_header(message):
    print("\n" + "=" * 75)
    print(message)
    print("=" * 75, flush=True)


def normalize_name(name):
    return (
        str(name).strip().lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def canonical_name(name):
    normalized = normalize_name(name)
    compact = normalized.replace("_", "")
    return ALIASES.get(
        normalized,
        ALIASES.get(compact, name),
    )


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON file: {path}")

    with open(path, "r") as file:
        data = json.load(file)

    return {
        canonical_name(key): value
        for key, value in data.items()
    }


def find_column(df, possible_names):
    normalized = {
        normalize_name(column): column
        for column in df.columns
    }

    for name in possible_names:
        key = normalize_name(name)
        if key in normalized:
            return normalized[key]

    return None


def read_category_file(folder, experiment, model_name):
    path = folder / "category_wise_metrics.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing category report: {path}"
        )

    df = pd.read_csv(path)

    category_col = find_column(
        df,
        ["Attack_Category", "Category", "Attack Category"],
    )

    if category_col is None:
        raise ValueError(
            f"No category column in {path.name}. "
            f"Columns found: {list(df.columns)}"
        )

    df = df.rename(columns={category_col: "Attack_Category"})

    # Normalize metric column names.
    rename = {}

    for column in df.columns:
        target = canonical_name(column)

        if target != column:
            rename[column] = target

    df = df.rename(columns=rename)

    # Convert source detection rate to recall.
    # Detection_Rate is treated as category-level detection rate.
    if "Recall" not in df.columns:
        if "Detection_Rate" in df.columns:
            df["Recall"] = df["Detection_Rate"]

        elif (
            "Detected_Records" in df.columns
            and "Total_Records" in df.columns
        ):
            total = pd.to_numeric(
                df["Total_Records"], errors="coerce"
            )
            detected = pd.to_numeric(
                df["Detected_Records"], errors="coerce"
            )

            df["Recall"] = np.where(
                total > 0,
                detected / total,
                np.nan,
            )

    # Do not invent F1 if the source report does not contain
    # sufficient information to calculate it.
    if "F1_Score" not in df.columns:
        df["F1_Score"] = np.nan

    # Preserve label information where supplied.
    label_col = find_column(df, ["Label"])

    if label_col and label_col != "Label":
        df = df.rename(columns={label_col: "Label"})

    df["Experiment"] = experiment
    df["Model"] = model_name

    return df


def safe_float(value):
    try:
        if value is None:
            return np.nan
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def save_chart(df, metric, output_path):
    pivot = df.pivot(
        index="Model",
        columns="Experiment",
        values=metric,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.72,
    )

    ax.set_title(
        f"{metric.replace('_', ' ')} Comparison",
        fontsize=14,
    )
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Experiment")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# 3. MAIN COMPARISON
# ============================================================

def main():

    print_header("MODEL COMPARISON - INPUT VERIFICATION")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists:\n{OUTPUT_DIR}\n"
            "No existing results will be overwritten. "
            "Choose a different output folder for another run."
        )

    metric_rows = []
    category_frames = []
    confusion_frames = []
    configurations = []

    # ========================================================
    # 4. READ SIX FINAL MODEL EVALUATIONS
    # ========================================================

    for model_name, paths in MODELS.items():

        for experiment in ["A", "B"]:

            folder = RESULTS_DIR / paths[experiment]
            json_name = paths[f"{experiment}_JSON"]

            print_header(
                f"READING EXPERIMENT {experiment} - {model_name}"
            )

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing result folder: {folder}"
                )

            metrics = read_json(folder / json_name)

            row = {
                "Experiment": experiment,
                "Model": model_name,
            }

            for metric in METRICS:
                row[metric] = safe_float(
                    metrics.get(metric)
                )

            extra_fields = [
                "Test_Records",
                "Benign_Test_Records",
                "Attack_Test_Records",
                "TN",
                "FP",
                "FN",
                "TP",
                "Threshold",
                "Target_Validation_FPR",
                "Actual_Validation_FPR",
                "Training_Time_Seconds",
                "Validation_Time_Seconds",
                "Elapsed_Time_Seconds",
                "Total_Time_Seconds",
                "Sampling_Used",
            ]

            for field in extra_fields:
                row[field] = metrics.get(field)

            metric_rows.append(row)

            print("Overall metrics loaded.")
            print(f"Test records: {row['Test_Records']}")
            print(f"Accuracy: {row['Accuracy']:.6f}")
            print(f"Recall: {row['Recall']:.6f}")
            print(f"F1-score: {row['F1_Score']:.6f}")

            # Category-wise report
            category_df = read_category_file(
                folder,
                experiment,
                model_name,
            )

            category_frames.append(category_df)

            print(
                "Category report loaded:",
                category_df["Attack_Category"].nunique(),
                "categories",
            )

            print(
                "Recall available:",
                category_df["Recall"].notna().sum(),
            )

            print(
                "F1 available:",
                category_df["F1_Score"].notna().sum(),
            )

            # Confusion matrix
            confusion_path = folder / "confusion_matrix.csv"

            if confusion_path.exists():
                confusion_df = pd.read_csv(confusion_path)
                confusion_df["Experiment"] = experiment
                confusion_df["Model"] = model_name
                confusion_frames.append(confusion_df)

            # Configuration
            config_candidates = [
                folder / "experiment_configuration.json",
                folder / "isolation_forest_configuration.json",
                folder / "lof_configuration.json",
                folder / "ocsvm_configuration.json",
            ]

            for config_path in config_candidates:
                if config_path.exists():
                    with open(config_path, "r") as file:
                        config = json.load(file)

                    configurations.append({
                        "Experiment": experiment,
                        "Model": model_name,
                        "Configuration": config,
                    })
                    break

    # ========================================================
    # 5. CREATE OUTPUT FOLDER
    # ========================================================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    # ========================================================
    # 6. OVERALL METRICS
    # ========================================================

    print_header("CREATING OVERALL MODEL COMPARISON")

    comparison_df = pd.DataFrame(metric_rows)

    comparison_df.to_csv(
        OUTPUT_DIR / "overall_model_comparison.csv",
        index=False,
    )

    percentage_df = comparison_df[
        ["Experiment", "Model"] + METRICS
    ].copy()

    for metric in METRICS:
        percentage_df[metric] = (
            percentage_df[metric] * 100
        ).round(4)

    percentage_df.to_csv(
        OUTPUT_DIR / "overall_model_comparison_percent.csv",
        index=False,
    )

    # ========================================================
    # 7. CATEGORY-WISE COMPARISON
    # ========================================================

    print_header("CREATING CATEGORY-WISE COMPARISON")

    category_all = pd.concat(
        category_frames,
        ignore_index=True,
        sort=False,
    )

    category_all.to_csv(
        OUTPUT_DIR / "all_category_metrics.csv",
        index=False,
    )

    # Category recall comparison.
    recall_pivot = category_all.pivot_table(
        index=["Experiment", "Attack_Category"],
        columns="Model",
        values="Recall",
        aggfunc="first",
    ).reset_index()

    recall_pivot.to_csv(
        OUTPUT_DIR / "category_wise_recall_comparison.csv",
        index=False,
    )

    # Category F1 comparison. Missing values remain blank.
    f1_pivot = category_all.pivot_table(
        index=["Experiment", "Attack_Category"],
        columns="Model",
        values="F1_Score",
        aggfunc="first",
    ).reset_index()

    f1_pivot.to_csv(
        OUTPUT_DIR / "category_wise_f1_comparison.csv",
        index=False,
    )

    # Weakest categories based on recall.
    weakest_rows = []

    for (experiment, model), group in category_all.groupby(
        ["Experiment", "Model"]
    ):
        available = group.dropna(subset=["Recall"])

        lowest = available.sort_values(
            "Recall",
            ascending=True,
        ).head(5)

        for _, item in lowest.iterrows():
            weakest_rows.append({
                "Experiment": experiment,
                "Model": model,
                "Attack_Category": item["Attack_Category"],
                "Recall": item["Recall"],
                "F1_Score": item["F1_Score"],
            })

    pd.DataFrame(weakest_rows).to_csv(
        OUTPUT_DIR / "five_weakest_categories_per_model.csv",
        index=False,
    )

    # ========================================================
    # 8. CONFUSION MATRICES
    # ========================================================

    print_header("SAVING CONFUSION MATRICES")

    if confusion_frames:
        confusion_all = pd.concat(
            confusion_frames,
            ignore_index=True,
            sort=False,
        )

        confusion_all.to_csv(
            OUTPUT_DIR / "all_confusion_matrices.csv",
            index=False,
        )

    # ========================================================
    # 9. MODEL CONFIGURATIONS
    # ========================================================

    with open(
        OUTPUT_DIR / "model_configurations.json", "w"
    ) as file:
        json.dump(configurations, file, indent=4)

    # ========================================================
    # 10. OVERALL PERFORMANCE CHARTS
    # ========================================================

    print_header("GENERATING OVERALL PERFORMANCE CHARTS")

    for metric in METRICS:
        save_chart(
            comparison_df,
            metric,
            OUTPUT_DIR / f"{metric.lower()}_comparison.png",
        )

        print(f"Saved {metric} chart.")

    # ========================================================
    # 11. CATEGORY RECALL CHARTS
    # ========================================================

    print_header("GENERATING CATEGORY RECALL CHARTS")

    for experiment in ["A", "B"]:

        subset = category_all[
            category_all["Experiment"] == experiment
        ].copy()

        # If Label is available, use attack records only.
        if "Label" in subset.columns:
            labels = pd.to_numeric(
                subset["Label"], errors="coerce"
            )

            attack_rows = subset[labels == 1]

            if not attack_rows.empty:
                subset = attack_rows

        pivot = subset.pivot_table(
            index="Attack_Category",
            columns="Model",
            values="Recall",
            aggfunc="first",
        )

        fig, ax = plt.subplots(figsize=(16, 9))

        pivot.plot(
            kind="bar",
            ax=ax,
            width=0.8,
        )

        ax.set_title(
            f"Attack Category Recall - Experiment {experiment}"
        )
        ax.set_ylabel("Recall")
        ax.set_xlabel("Attack Category")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Model")
        plt.xticks(rotation=75, ha="right")
        plt.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"category_recall_experiment_{experiment}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved Experiment {experiment} category chart.")

    # ========================================================
    # 12. RESEARCH SUMMARY
    # ========================================================

    print_header("CREATING RESEARCH SUMMARY")

    lines = [
        "# Comprehensive Model Comparison",
        "",
        "## Experimental design",
        "",
        "- Experiment A: source-file-based split.",
        "- Experiment B: random row-based split.",
        "- All three anomaly detection models were evaluated.",
        "- All final test evaluations processed the complete test sets.",
        "- Approximate LOF and RFF-SGD OCSVM are labelled as approximate methods.",
        "",
        "## Overall results",
        "",
        "| Experiment | Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['Experiment']} "
            f"| {row['Model']} "
            f"| {row['Accuracy']:.6f} "
            f"| {row['Precision']:.6f} "
            f"| {row['Recall']:.6f} "
            f"| {row['F1_Score']:.6f} "
            f"| {row['FPR']:.6f} "
            f"| {row['ROC_AUC']:.6f} "
            f"| {row['PR_AUC']:.6f} |"
        )

    lines.extend([
        "",
        "## Category-wise reporting",
        "",
        "Category-level Detection_Rate is treated as category-level Recall.",
        "Missing category-level F1 values are left unavailable rather than invented.",
        "",
        "## Interpretation",
        "",
        "1. Experiment A evaluates generalisation to unseen source files.",
        "2. Experiment B allows source-file overlap across splits.",
        "3. Threshold-based metrics use validation-calibrated thresholds.",
        "4. ROC-AUC and PR-AUC assess anomaly-score ranking.",
        "5. Category-wise recall should be examined for attack-specific weaknesses.",
        "6. Approximate LOF and approximate RFF-SGD OCSVM must be identified clearly.",
        "",
        "## Limitations",
        "",
        "This is a descriptive comparison, not a statistical significance test.",
        "Experiment A and Experiment B have different split designs.",
        "Execution times should only be compared when measurement stages match.",
        "Unavailable source metrics have not been fabricated.",
    ])

    with open(
        OUTPUT_DIR / "comparison_research_summary.md", "w"
    ) as file:
        file.write("\n".join(lines))

    # ========================================================
    # 13. FINAL TERMINAL SUMMARY
    # ========================================================

    print_header("FINAL MODEL COMPARISON")

    display_columns = [
        "Experiment",
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "FPR",
        "ROC_AUC",
        "PR_AUC",
    ]

    print(
        comparison_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print_header("CATEGORY COVERAGE")

    for experiment in ["A", "B"]:

        subset = category_all[
            category_all["Experiment"] == experiment
        ]

        for model in MODELS:
            model_subset = subset[
                subset["Model"] == model
            ]

            print(
                f"Experiment {experiment} | {model}: "
                f"{model_subset['Attack_Category'].nunique()} categories"
            )

    print_header("OUTPUT FILES")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path.name)

    print_header("MODEL COMPARISON COMPLETED")

    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
