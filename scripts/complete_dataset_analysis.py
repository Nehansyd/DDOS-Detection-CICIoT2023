import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_DIR = Path("dataset/extracted/CSV")
RESULT_DIR = Path("results")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100000

# =====================================================
# 2. FIND ALL CSV FILES
# =====================================================

files = sorted(DATA_DIR.rglob("*.csv"))

print("=" * 70)
print("COMPLETE CICIoT2023 DATASET ANALYSIS")
print("=" * 70)

print("Total CSV files found:", len(files))

# =====================================================
# 3. INITIALIZE REPORTS
# =====================================================

inventory = []
feature_reports = []
category_reports = []

# =====================================================
# 4. ANALYZE EACH CSV FILE
# =====================================================

for index, file in enumerate(files, start=1):

    print(f"\n[{index}/{len(files)}] Analyzing: {file.name}")

    category = file.parent.name

    total_rows = 0
    missing_values = None
    infinite_values = None
    duplicate_count = 0
    feature_names = None
    data_types = None

    unique_values = None
    minimum_values = None
    maximum_values = None

    try:

        # Process large files in chunks
        for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE):

            total_rows += len(chunk)

            # Feature names
            if feature_names is None:

                feature_names = chunk.columns.tolist()

                missing_values = pd.Series(
                    0, index=feature_names, dtype="int64"
                )

                infinite_values = pd.Series(
                    0, index=feature_names, dtype="int64"
                )

                unique_values = {
                    col: set() for col in feature_names
                }

                minimum_values = pd.Series(
                    np.inf, index=feature_names
                )

                maximum_values = pd.Series(
                    -np.inf, index=feature_names
                )

                data_types = chunk.dtypes.astype(str).to_dict()

            # Missing values
            missing_values += chunk.isnull().sum()

            # Numeric features
            numeric = chunk.select_dtypes(include=np.number)

            # Infinite values
            infinite_values += np.isinf(numeric).sum().reindex(
                feature_names, fill_value=0
            )

            # Duplicate rows within each chunk
            duplicate_count += chunk.duplicated().sum()

            # Unique values and feature ranges
            for col in numeric.columns:

                values = chunk[col].dropna()

                unique_values[col].update(values.unique().tolist())

                if len(values) > 0:

                    minimum_values[col] = min(
                        minimum_values[col], values.min()
                    )

                    maximum_values[col] = max(
                        maximum_values[col], values.max()
                    )

        # =================================================
        # 5. FILE INVENTORY
        # =================================================

        inventory.append({

            "File": file.name,
            "Category": category,
            "Rows": total_rows,
            "Columns": len(feature_names),
            "Path": str(file)

        })

        # =================================================
        # 6. FEATURE QUALITY REPORT
        # =================================================

        for col in feature_names:

            feature_reports.append({

                "File": file.name,
                "Category": category,
                "Feature": col,
                "Data_Type": data_types[col],
                "Unique_Values": len(unique_values[col]),
                "Missing_Values": missing_values[col],
                "Infinite_Values": infinite_values[col],
                "Minimum": minimum_values[col],
                "Maximum": maximum_values[col]

            })

        # =================================================
        # 7. CATEGORY SUMMARY
        # =================================================

        category_reports.append({

            "File": file.name,
            "Category": category,
            "Total_Rows": total_rows,
            "Duplicate_Rows_Within_Chunks": duplicate_count,
            "Missing_Values": missing_values.sum(),
            "Infinite_Values": infinite_values.sum()

        })

        print("Records:", total_rows)
        print("Features:", len(feature_names))
        print("Missing values:", missing_values.sum())
        print("Infinite values:", infinite_values.sum())
        print("Duplicate rows within chunks:", duplicate_count)

    except Exception as e:

        print("ERROR:", file.name, e)

# =====================================================
# 8. SAVE REPORTS
# =====================================================

inventory_df = pd.DataFrame(inventory)

features_df = pd.DataFrame(feature_reports)

categories_df = pd.DataFrame(category_reports)

inventory_df.to_csv(
    RESULT_DIR / "complete_inventory.csv", index=False
)

features_df.to_csv(
    RESULT_DIR / "complete_feature_quality.csv", index=False
)

categories_df.to_csv(
    RESULT_DIR / "complete_category_analysis.csv", index=False
)

# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 70)
print("FINAL DATASET SUMMARY")
print("=" * 70)

print("Total files analyzed:", len(inventory_df))

print("Total records:", inventory_df["Rows"].sum())

print("\nRecords by category:")

print(
    inventory_df.groupby("Category")["Rows"]
    .agg(["count", "sum"])
    .sort_values("sum", ascending=False)
)

print("\nREPORTS SAVED:")
print("1. results/complete_inventory.csv")
print("2. results/complete_feature_quality.csv")
print("3. results/complete_category_analysis.csv")

print("\nCOMPLETE DATASET ANALYSIS FINISHED")