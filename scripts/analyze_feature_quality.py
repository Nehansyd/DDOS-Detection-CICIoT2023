
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("dataset/extracted/CSV")

FILES = {
    "BENIGN": "Benign_Final/BenignTraffic.pcap.csv",
    "DDoS_ICMP": "DDoS-ICMP_Flood/DDoS-ICMP_Flood.pcap.csv",
    "DDoS_UDP": "DDoS-UDP_Flood/DDoS-UDP_Flood.pcap.csv",
    "DoS_SYN": "DoS-SYN_Flood/DoS-SYN_Flood.pcap.csv"
}

frames = []

for category, filename in FILES.items():
    path = DATA_DIR / filename
    print(f"Loading {category}...")

    df = pd.read_csv(path)

    # Retain category separately; do not use it as a model feature.
    df["Category"] = category
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

features = data.drop(columns=["Category"])

print("\nTotal records:", len(data))
print("Total features:", len(features.columns))

print("\nConstant features across combined data:")
constant = features.columns[
    features.nunique(dropna=False) <= 1
].tolist()
print(constant)

print("\nUnique values per feature:")
print(features.nunique().sort_values().to_string())

print("\nMissing values:")
print(features.isnull().sum().sort_values(ascending=False).head(10))

print("\nInfinite values:")
numeric = features.select_dtypes(include=np.number)
print(np.isinf(numeric).sum().sort_values(ascending=False).head(10))

# Save the feature quality report
report_path = Path("results/feature_quality_report.txt")
report_path.parent.mkdir(parents=True, exist_ok=True)

with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"Total records: {len(data)}\n")
    f.write(f"Total features: {len(features.columns)}\n")
    f.write(f"Constant features: {constant}\n")
    f.write("\nUnique values per feature:\n")
    f.write(features.nunique().sort_values().to_string())
    f.write("\n\nMissing values:\n")
    f.write(features.isnull().sum().to_string())
    f.write("\n\nInfinite values:\n")
    f.write(np.isinf(numeric).sum().to_string())

print("\nFEATURE QUALITY ANALYSIS COMPLETED")
