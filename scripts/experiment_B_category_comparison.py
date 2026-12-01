
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"

MODEL_FOLDERS = {
    "Isolation Forest":
        RESULTS_DIR / "experiment_B/isolation_forest_final_test",

    "Approximate LOF":
        RESULTS_DIR / "experiment_B/lof_final_test",

    "Approximate OCSVM":
        RESULTS_DIR / "experiment_B/ocsvm_final_test",
}

OUTPUT_DIR = (
    RESULTS_DIR / "experiment_B/category_comparison"
)

EXPECTED_ATTACK_CATEGORIES = 33

BENIGN_CATEGORY = "Benign_Final"


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_header(message):
    print("\n" + "=" * 75)
    print(message)
    print("=" * 75, flush=True)


def load_category_file(model_name, folder):

    path = folder / "category_wise_metrics.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Category report not found: {path}"
        )

    df = pd.read_csv(path)

    if "Attack_Category" not in df.columns:
        raise ValueError(
            f"Attack_Category column missing in {path}"
        )

    print(f"\nLoading: {model_name}")
    print("Columns:", df.columns.tolist())

    # Remove benign traffic from attack-category comparison.
    df = df[
        df["Attack_Category"] != BENIGN_CATEGORY
    ].copy()

    # Check required fields.
    required = ["Attack_Category", "Recall"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{model_name} missing columns: {missing}"
        )

    # Validate category uniqueness.
    if df["Attack_Category"].duplicated().any():
        raise ValueError(
            f"Duplicate attack categories in {model_name}"
        )

    df["Recall"] = pd.to_numeric(
        df["Recall"],
        errors="coerce",
    )

    if df["Recall"].isna().any():
        raise ValueError(
            f"Missing recall values in {model_name}"
        )

    if not df["Recall"].between(0, 1).all():
        raise ValueError(
            f"Recall outside 0-1 range in {model_name}"
        )

    # Standardise count column names.
    if "Records" in df.columns:
        df = df.rename(
            columns={"Records": "Total_Records"}
        )

    if "Detected" in df.columns:
        df = df.rename(
            columns={"Detected": "Detected_Records"}
        )

    if "Missed" in df.columns:
        df = df.rename(
            columns={"Missed": "Missed_Records"}
        )

    # OCSVM uses TP and FN for attack records.
    if "TP" in df.columns and "Detected_Records" not in df.columns:
        df["Detected_Records"] = df["TP"]

    if "FN" in df.columns and "Missed_Records" not in df.columns:
        df["Missed_Records"] = df["FN"]

    if (
        "Total_Records" not in df.columns
        and "Detected_Records" in df.columns
        and "Missed_Records" in df.columns
    ):
        df["Total_Records"] = (
            df["Detected_Records"] + df["Missed_Records"]
        )

    return df


# ============================================================
# 3. MAIN
# ============================================================

def main():

    print_header(
        "EXPERIMENT B - CATEGORY-WISE MODEL COMPARISON"
    )

    # Protect previous results.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n{OUTPUT_DIR}\n"
            "No files will be overwritten."
        )

    # ========================================================
    # 4. LOAD ALL THREE REPORTS
    # ========================================================

    model_data = {}

    for model_name, folder in MODEL_FOLDERS.items():

        if not folder.exists():
            raise FileNotFoundError(
                f"Model folder not found: {folder}"
            )

        df = load_category_file(model_name, folder)

        model_data[model_name] = df

        print(
            f"Attack categories: "
            f"{df['Attack_Category'].nunique()}"
        )

    # ========================================================
    # 5. VERIFY CATEGORY CONSISTENCY
    # ========================================================

    print_header("VERIFYING THE 33 ATTACK CATEGORIES")

    category_sets = {
        name: set(df["Attack_Category"])
        for name, df in model_data.items()
    }

    reference_categories = category_sets[
        "Isolation Forest"
    ]

    for model_name, categories in category_sets.items():

        if categories != reference_categories:

            missing = sorted(
                reference_categories - categories
            )

            extra = sorted(
                categories - reference_categories
            )

            raise ValueError(
                f"Category mismatch in {model_name}.\n"
                f"Missing: {missing}\n"
                f"Extra: {extra}"
            )

        print(
            f"{model_name}: "
            f"{len(categories)} matching categories"
        )

    if len(reference_categories) != EXPECTED_ATTACK_CATEGORIES:
        raise ValueError(
            f"Expected {EXPECTED_ATTACK_CATEGORIES} attack categories, "
            f"found {len(reference_categories)}."
        )

    print("\nCategory verification PASSED.")

    # ========================================================
    # 6. MERGE RECALL RESULTS
    # ========================================================

    print_header("BUILDING RECALL COMPARISON")

    comparison = pd.DataFrame({
        "Attack_Category": sorted(reference_categories)
    })

    for model_name, df in model_data.items():

        selected = df[
            ["Attack_Category", "Recall"]
        ].copy()

        selected = selected.rename(
            columns={"Recall": model_name}
        )

        comparison = comparison.merge(
            selected,
            on="Attack_Category",
            how="left",
            validate="one_to_one",
        )

    if comparison.isna().any().any():
        raise ValueError(
            "Missing category recall values after merging."
        )

    # ========================================================
    # 7. ADD RECORD COUNTS
    # ========================================================

    print_header("VERIFYING CATEGORY RECORD COUNTS")

    count_frames = []

    for model_name, df in model_data.items():

        if "Total_Records" not in df.columns:
            raise ValueError(
                f"Total record count unavailable for {model_name}."
            )

        count_df = df[
            ["Attack_Category", "Total_Records"]
        ].copy()

        count_df = count_df.rename(
            columns={
                "Total_Records": f"{model_name}_Records"
            }
        )

        count_frames.append(count_df)

    for count_df in count_frames:

        comparison = comparison.merge(
            count_df,
            on="Attack_Category",
            how="left",
            validate="one_to_one",
        )

    record_columns = [
        "Isolation Forest_Records",
        "Approximate LOF_Records",
        "Approximate OCSVM_Records",
    ]

    if comparison[record_columns].isna().any().any():
        raise ValueError(
            "Missing record counts for one or more categories."
        )

    # Compare category record counts across models.
    comparison["Record_Counts_Match"] = (
        comparison[record_columns].nunique(axis=1) == 1
    )

    # ========================================================
    # 8. DETERMINE BEST MODEL PER CATEGORY
    # ========================================================

    model_columns = [
        "Isolation Forest",
        "Approximate LOF",
        "Approximate OCSVM",
    ]

    comparison["Best_Recall_Model"] = (
        comparison[model_columns]
        .idxmax(axis=1)
    )

    comparison["Best_Recall"] = (
        comparison[model_columns].max(axis=1)
    )

    comparison["Lowest_Recall_Model"] = (
        comparison[model_columns]
        .idxmin(axis=1)
    )

    comparison["Lowest_Recall"] = (
        comparison[model_columns].min(axis=1)
    )

    # ========================================================
    # 9. SAVE RESULTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "category_recall_comparison.csv",
        index=False,
    )

    # Percentage version for easy reading.
    percentage = comparison.copy()

    for column in model_columns:
        percentage[column] *= 100

    percentage["Best_Recall"] *= 100
    percentage["Lowest_Recall"] *= 100

    percentage.to_csv(
        OUTPUT_DIR / "category_recall_comparison_percent.csv",
        index=False,
    )

    # ========================================================
    # 10. CATEGORY PERFORMANCE RANKING
    # ========================================================

    print_header("CATEGORY PERFORMANCE RANKING")

    ranking_rows = []

    for model_name in model_columns:

        ranked = comparison[
            ["Attack_Category", model_name]
        ].sort_values(
            model_name,
            ascending=False,
        )

        for rank, (_, row) in enumerate(
            ranked.iterrows(),
            start=1,
        ):

            ranking_rows.append({
                "Model": model_name,
                "Rank": rank,
                "Attack_Category": row["Attack_Category"],
                "Recall": row[model_name],
            })

    ranking_df = pd.DataFrame(ranking_rows)

    ranking_df.to_csv(
        OUTPUT_DIR / "category_performance_ranking.csv",
        index=False,
    )

    # ========================================================
    # 11. BEST AND WEAKEST CATEGORIES
    # ========================================================

    best_weakest_rows = []

    for model_name in model_columns:

        sorted_df = comparison[
            ["Attack_Category", model_name]
        ].sort_values(
            model_name,
            ascending=False,
        )

        for _, row in sorted_df.head(5).iterrows():

            best_weakest_rows.append({
                "Model": model_name,
                "Performance": "Best",
                "Attack_Category": row["Attack_Category"],
                "Recall": row[model_name],
            })

        for _, row in sorted_df.tail(5).iterrows():

            best_weakest_rows.append({
                "Model": model_name,
                "Performance": "Weakest",
                "Attack_Category": row["Attack_Category"],
                "Recall": row[model_name],
            })

    pd.DataFrame(best_weakest_rows).to_csv(
        OUTPUT_DIR / "best_and_weakest_categories.csv",
        index=False,
    )

    # ========================================================
    # 12. MODEL-WISE CATEGORY SUMMARY
    # ========================================================

    summary_rows = []

    for model_name in model_columns:

        values = comparison[model_name]

        summary_rows.append({
            "Model": model_name,
            "Attack_Categories": len(values),
            "Mean_Category_Recall": values.mean(),
            "Median_Category_Recall": values.median(),
            "Minimum_Category_Recall": values.min(),
            "Maximum_Category_Recall": values.max(),
            "Categories_Above_90_Percent": int(
                (values >= 0.90).sum()
            ),
            "Categories_Below_50_Percent": int(
                (values < 0.50).sum()
            ),
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        OUTPUT_DIR / "category_summary_by_model.csv",
        index=False,
    )

    # ========================================================
    # 13. CATEGORY RECALL CHART
    # ========================================================

    print_header("GENERATING CATEGORY RECALL CHART")

    chart_data = comparison.set_index(
        "Attack_Category"
    )[model_columns]

    fig, ax = plt.subplots(figsize=(19, 10))

    chart_data.plot(
        kind="bar",
        ax=ax,
        width=0.82,
    )

    ax.set_title(
        "Experiment B - Recall Across 33 Attack Categories",
        fontsize=16,
    )

    ax.set_xlabel("Attack Category")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.05)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    ax.legend(
        title="Model",
        loc="lower right",
    )

    plt.xticks(
        rotation=75,
        ha="right",
    )

    plt.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "category_recall_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Category recall chart saved.")

    # ========================================================
    # 14. RESEARCH INTERPRETATION
    # ========================================================

    print_header("GENERATING RESEARCH SUMMARY")

    summary_lines = [
        "# Experiment B - Category-Wise Model Comparison",
        "",
        "## Dataset",
        "",
        "- CICIoT2023",
        "- 33 attack categories",
        "- Benign_Final excluded from attack-category comparison",
        "- Three anomaly detection models",
        "",
        "## Method",
        "",
        "Category-wise recall is used as the common comparison metric.",
        "Category-wise F1 and precision are not compared because",
        "the source reports do not provide equivalent category-level",
        "false-positive attribution for all three models.",
        "",
        "## Model summary",
        "",
        summary_df.to_string(index=False),
        "",
        "## Important methodological note",
        "",
        "The three models are compared on the same 33 attack categories.",
        "The original category-level reports are preserved.",
        "This comparison does not use the benign class as an attack category.",
        "",
        "Experiment B uses a random row-based split and may contain",
        "source-file overlap between training, validation and test sets.",
        "",
        "Approximate LOF uses HNSW-based neighbour search.",
        "Approximate OCSVM uses an RFF feature map and incremental SGD.",
    ]

    with open(
        OUTPUT_DIR / "category_comparison_research_summary.md",
        "w",
    ) as file:

        file.write("\n".join(summary_lines))

    # ========================================================
    # 15. FINAL TERMINAL OUTPUT
    # ========================================================

    print_header("CATEGORY RECALL COMPARISON")

    display_df = comparison[
        ["Attack_Category"] + model_columns + [
            "Best_Recall_Model"
        ]
    ].copy()

    for column in model_columns:
        display_df[column] *= 100

    print(
        display_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}%",
        )
    )

    print_header("MODEL-WISE CATEGORY SUMMARY")

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print_header("RECORD COUNT VERIFICATION")

    print(
        "Categories with matching record counts:",
        int(comparison["Record_Counts_Match"].sum()),
        "/",
        len(comparison),
    )

    if not comparison["Record_Counts_Match"].all():
        print(
            "WARNING: Some category record counts differ. "
            "Inspect category_recall_comparison.csv."
        )

    print_header("OUTPUT FILES")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path.name)

    print_header("EXPERIMENT B CATEGORY COMPARISON COMPLETED")

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

