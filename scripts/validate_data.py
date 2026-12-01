
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("dataset/extracted/CSV")

FILES = [
    "Benign_Final/BenignTraffic.pcap.csv",
    "DDoS-ICMP_Flood/DDoS-ICMP_Flood.pcap.csv",
    "DDoS-UDP_Flood/DDoS-UDP_Flood.pcap.csv",
    "DoS-SYN_Flood/DoS-SYN_Flood.pcap.csv"
]

for filename in FILES:
    path = DATA_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not path.exists():
        print("File not found!")
        continue

    df = pd.read_csv(path, nrows=20000)

    print("Sample rows:", len(df))
    print("Columns:", len(df.columns))

    print("\nData types:")
    print(df.dtypes.value_counts())

    print("\nNon-numeric columns:")
    print(df.select_dtypes(exclude=np.number).columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    numeric = df.select_dtypes(include=np.number)

    print("\nInfinite values:")
    print(np.isinf(numeric).sum().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nSample statistics:")
    print(numeric.describe().round(2))

print("\nDATA VALIDATION COMPLETED")
