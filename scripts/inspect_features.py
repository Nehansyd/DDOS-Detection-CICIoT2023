
import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/extracted/CSV")

FILES = {
    "BENIGN": "Benign_Final/BenignTraffic.pcap.csv",
    "DDoS_ICMP": "DDoS-ICMP_Flood/DDoS-ICMP_Flood.pcap.csv",
    "DDoS_UDP": "DDoS-UDP_Flood/DDoS-UDP_Flood.pcap.csv",
    "DoS_SYN": "DoS-SYN_Flood/DoS-SYN_Flood.pcap.csv"
}

for category, filename in FILES.items():
    path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print("CATEGORY:", category)
    print("=" * 60)

    df = pd.read_csv(path, nrows=1000)

    print("Total columns:", len(df.columns))

    for i, column in enumerate(df.columns, start=1):
        print(f"{i:02d}. {column}")

    print("\nConstant-value columns:")
    print(df.columns[df.nunique(dropna=False) <= 1].tolist())

print("\nFEATURE INSPECTION COMPLETED")
