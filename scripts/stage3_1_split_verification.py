
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "processed" / "stage3"
OUTPUT_DIR = ROOT / "results" / "stage3_verification"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

all_results = []

print("=" * 65)
print("STAGE 3.1 - SPLIT DISTRIBUTION VERIFICATION")
print("=" * 65)

for split in SPLITS:

    path = DATA_DIR / f"{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    parquet = pq.ParquetFile(path)

    counts = {}

    for batch in parquet.iter_batches(
        batch_size=100_000,
        columns=["Attack_Category", "Label"]
    ):

        df = batch.to_pandas()

        grouped = df.groupby(
            ["Attack_Category", "Label"]
        ).size()

        for (category, label), count in grouped.items():

            key = (str(category), int(label))
            counts[key] = counts.get(key, 0) + int(count)

    print(f"\n{split.upper()}")

    for (category, label), count in sorted(counts.items()):

        label_name = "Benign" if label == 0 else "Attack"

        all_results.append({
            "Split": split,
            "Attack_Category": category,
            "Label": label,
            "Label_Name": label_name,
            "Records": count
        })

        print(f"{category}: {count:,}")

    benign = sum(
        count for (category, label), count in counts.items()
        if label == 0
    )

    attack = sum(
        count for (category, label), count in counts.items()
        if label == 1
    )

    print(f"\nBenign total: {benign:,}")
    print(f"Attack total: {attack:,}")
    print(f"Total: {benign + attack:,}")

report = pd.DataFrame(all_results)

report.to_csv(
    OUTPUT_DIR / "split_category_distribution.csv",
    index=False
)

summary = report.pivot_table(
    index="Split",
    columns="Label_Name",
    values="Records",
    aggfunc="sum",
    fill_value=0
).reset_index()

summary["Total"] = (
    summary.get("Benign", 0) + summary.get("Attack", 0)
)

summary.to_csv(
    OUTPUT_DIR / "split_label_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("SPLIT VERIFICATION COMPLETED")
print("=" * 65)

print(summary.to_string(index=False))

print(f"\nReports saved in: {OUTPUT_DIR}")
