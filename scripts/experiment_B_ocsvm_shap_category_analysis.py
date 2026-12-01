
from pathlib import Path
import json
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

SOURCE = (
    PROJECT / "results/experiment_B/"
    "ocsvm_analytic_shap_full_validation_v2/"
    "category_wise_feature_importance.csv"
)

OUTPUT = (
    PROJECT / "results/experiment_B/"
    "ocsvm_shap_category_analysis_v1"
)

EXPECTED_CATEGORIES = 33
EXPECTED_VALIDATION = 23001190

def main():
    print("=" * 65)
    print("OCSVM SHAP — CATEGORY-WISE FEATURE ANALYSIS")
    print("=" * 65)

    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    OUTPUT.mkdir(parents=True)

    df = pd.read_csv(SOURCE)

    required = {
        "Attack_Category",
        "Records",
        "Feature",
        "Mean_Absolute_SHAP",
        "Mean_Signed_SHAP"
    }

    if not required.issubset(df.columns):
        raise ValueError("Unexpected category SHAP file structure.")

    # Remove benign category from attack-specific analysis.
    attack_df = df[
        df["Attack_Category"] != "Benign_Final"
    ].copy()

    categories = sorted(
        attack_df["Attack_Category"].unique()
    )

    if len(categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected 33 attack categories, found {len(categories)}."
        )

    if attack_df.duplicated(
        ["Attack_Category", "Feature"]
    ).any():
        raise ValueError("Duplicate category-feature combinations found.")

    category_counts = (
        attack_df.groupby("Attack_Category")["Records"]
        .first()
    )

    if len(category_counts) != EXPECTED_CATEGORIES:
        raise ValueError("Category count verification failed.")

    # Each category must contain exactly 39 feature rows.
    feature_counts = attack_df.groupby(
        "Attack_Category"
    )["Feature"].nunique()

    if not (feature_counts == 39).all():
        raise ValueError("Some categories do not contain all 39 features.")

    # Every validation record must belong to one category.
    total_records = int(
        sum(
            count
            for category, count in category_counts.items()
        )
    )

    # Benign records are stored under Benign_Final.
    benign_rows = df[
        df["Attack_Category"] == "Benign_Final"
    ]

    benign_records = (
        int(benign_rows["Records"].iloc[0])
        if not benign_rows.empty else 0
    )

    if total_records + benign_records != EXPECTED_VALIDATION:
        raise ValueError(
            "Category record totals do not match validation total. "
            f"Attack={total_records:,}, benign={benign_records:,}, "
            f"validation={EXPECTED_VALIDATION:,}"
        )

    print("[PASS] Exactly 33 attack categories.")
    print("[PASS] All 39 features available for every category.")
    print("[PASS] Validation record totals match.")

    # Rank features within each category.
    attack_df["Category_Feature_Rank"] = (
        attack_df.groupby("Attack_Category")[
            "Mean_Absolute_SHAP"
        ]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    attack_df = attack_df.sort_values(
        ["Attack_Category", "Category_Feature_Rank"]
    )

    attack_df.to_csv(
        OUTPUT / "all_attack_category_feature_rankings.csv",
        index=False
    )

    top_features = attack_df[
        attack_df["Category_Feature_Rank"] <= 10
    ].copy()

    top_features.to_csv(
        OUTPUT / "top_10_features_per_attack_category.csv",
        index=False
    )

    # How often does each feature appear among top 5 and top 10?
    stability = (
        attack_df.assign(
            In_Top_5=attack_df["Category_Feature_Rank"] <= 5,
            In_Top_10=attack_df["Category_Feature_Rank"] <= 10
        )
        .groupby("Feature")
        .agg(
            Mean_SHAP_Importance=(
                "Mean_Absolute_SHAP", "mean"
            ),
            Median_SHAP_Importance=(
                "Mean_Absolute_SHAP", "median"
            ),
            Categories_Top_5=("In_Top_5", "sum"),
            Categories_Top_10=("In_Top_10", "sum"),
            Mean_Category_Rank=(
                "Category_Feature_Rank", "mean"
            )
        )
        .reset_index()
    )

    stability["Top_5_Percentage"] = (
        stability["Categories_Top_5"]
        / EXPECTED_CATEGORIES * 100
    )

    stability["Top_10_Percentage"] = (
        stability["Categories_Top_10"]
        / EXPECTED_CATEGORIES * 100
    )

    stability = stability.sort_values(
        ["Categories_Top_5", "Mean_SHAP_Importance"],
        ascending=[False, False]
    )

    stability.to_csv(
        OUTPUT / "cross_category_feature_stability.csv",
        index=False
    )

    # Category summary.
    category_summary = (
        attack_df.groupby("Attack_Category")
        .agg(
            Records=("Records", "first"),
            Highest_Feature_Importance=(
                "Mean_Absolute_SHAP", "max"
            ),
            Average_Feature_Importance=(
                "Mean_Absolute_SHAP", "mean"
            )
        )
        .reset_index()
    )

    top_by_category = (
        attack_df.loc[
            attack_df.groupby("Attack_Category")[
                "Mean_Absolute_SHAP"
            ].idxmax()
        ][
            [
                "Attack_Category",
                "Feature",
                "Mean_Absolute_SHAP"
            ]
        ]
        .rename(columns={
            "Feature": "Most_Important_Feature"
        })
    )

    category_summary = category_summary.merge(
        top_by_category,
        on="Attack_Category"
    )

    category_summary.to_csv(
        OUTPUT / "category_summary.csv",
        index=False
    )

    summary = {
        "model": "RFF-based Approximate OCSVM",
        "experiment": "B",
        "source": str(SOURCE),
        "attack_categories": len(categories),
        "features_per_category": 39,
        "attack_records": total_records,
        "benign_records": benign_records,
        "validation_records": EXPECTED_VALIDATION,
        "category_record_totals_verified": True,
        "benign_excluded_from_attack_ranking": True,
        "outputs": [
            "all_attack_category_feature_rankings.csv",
            "top_10_features_per_attack_category.csv",
            "cross_category_feature_stability.csv",
            "category_summary.csv"
        ]
    }

    with open(
        OUTPUT / "category_analysis_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("CATEGORY ANALYSIS COMPLETED")
    print("=" * 65)
    print(json.dumps(summary, indent=4))

    print("\nMost consistently important features:")
    print(stability.head(15).to_string(index=False))

    print("\nMost important feature by attack category:")
    print(
        category_summary[
            [
                "Attack_Category",
                "Records",
                "Most_Important_Feature",
                "Highest_Feature_Importance"
            ]
        ].to_string(index=False)
    )

    print("\nOutput:", OUTPUT)


if __name__ == "__main__":
    main()

