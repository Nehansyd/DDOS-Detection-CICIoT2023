import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/extracted/CSV")
OUTPUT = Path("results/dataset_inventory.csv")

records = []

files = list(DATA_DIR.rglob("*.csv"))

print("Total CSV files found:", len(files))

for i, file in enumerate(files, start=1):

    try:
        row_count = sum(
            1 for _ in open(file, encoding="utf-8", errors="ignore")
        ) - 1

        category = file.parent.name

        records.append({
            "File": file.name,
            "Category": category,
            "Rows": row_count,
            "Path": str(file)
        })

        print(f"[{i}/{len(files)}] {file.name}: {row_count}")

    except Exception as e:
        print("Error:", file.name, e)

df = pd.DataFrame(records)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT, index=False)

print("\n========== INVENTORY SUMMARY ==========")
print("Total files:", len(df))
print("Total records:", df["Rows"].sum())

print("\nRecords by category:")
print(
    df.groupby("Category")["Rows"]
    .agg(["count", "sum"])
    .sort_values("sum", ascending=False)
)

print("\nInventory saved to:", OUTPUT)