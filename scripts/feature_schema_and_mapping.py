import pandas as pd
from pathlib import Path

# ============================================================
# CICIoT2023: FEATURE SCHEMA VERIFICATION + FEATURE MAPPING
# No missing/infinite/duplicate-row/constant-feature analysis.
# ============================================================

DATA_DIR = Path("dataset/extracted/CSV")
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000
MAX_PROFILE_VALUES = 100  # Limit memory used for value-type profiling.

# These are preliminary semantic mappings based on feature names.
# Confirm exact definitions/units against the official dataset documentation.
FEATURE_MAP = {
    "Header_Length": ("Packet/header", "Header length; exact definition/unit needs documentation check."),
    "Protocol Type": ("Protocol", "Numeric protocol identifier/encoding; verify its encoding."),
    "Time_To_Live": ("Packet/header", "IP time-to-live (TTL) value."),
    "Rate": ("Traffic measurement", "Traffic rate; verify calculation and unit."),
    "fin_flag_number": ("TCP flags", "FIN-flag-related feature; verify exact calculation."),
    "syn_flag_number": ("TCP flags", "SYN-flag-related feature; verify exact calculation."),
    "rst_flag_number": ("TCP flags", "RST-flag-related feature; verify exact calculation."),
    "psh_flag_number": ("TCP flags", "PSH-flag-related feature; verify exact calculation."),
    "ack_flag_number": ("TCP flags", "ACK-flag-related feature; verify exact calculation."),
    "ece_flag_number": ("TCP flags", "ECE-flag-related feature; verify exact calculation."),
    "cwr_flag_number": ("TCP flags", "CWR-flag-related feature; verify exact calculation."),
    "ack_count": ("Packet/flag counts", "ACK-related count; verify aggregation."),
    "syn_count": ("Packet/flag counts", "SYN-related count; verify aggregation."),
    "fin_count": ("Packet/flag counts", "FIN-related count; verify aggregation."),
    "rst_count": ("Packet/flag counts", "RST-related count; verify aggregation."),
    "HTTP": ("Protocol/service indicators", "HTTP-related indicator or count; verify encoding."),
    "HTTPS": ("Protocol/service indicators", "HTTPS-related indicator or count; verify encoding."),
    "DNS": ("Protocol/service indicators", "DNS-related indicator or count; verify encoding."),
    "Telnet": ("Protocol/service indicators", "Telnet-related indicator or count; verify encoding."),
    "SMTP": ("Protocol/service indicators", "SMTP-related indicator or count; verify encoding."),
    "SSH": ("Protocol/service indicators", "SSH-related indicator or count; verify encoding."),
    "IRC": ("Protocol/service indicators", "IRC-related indicator or count; verify encoding."),
    "TCP": ("Protocol/service indicators", "TCP-related indicator or count; verify encoding."),
    "UDP": ("Protocol/service indicators", "UDP-related indicator or count; verify encoding."),
    "DHCP": ("Protocol/service indicators", "DHCP-related indicator or count; verify encoding."),
    "ARP": ("Protocol/service indicators", "ARP-related indicator or count; verify encoding."),
    "ICMP": ("Protocol/service indicators", "ICMP-related indicator or count; verify encoding."),
    "IGMP": ("Protocol/service indicators", "IGMP-related indicator or count; verify encoding."),
    "IPv": ("Protocol/service indicators", "IPv-related feature; verify exact meaning/encoding."),
    "LLC": ("Protocol/service indicators", "LLC-related feature; verify exact meaning/encoding."),
    "Tot sum": ("Traffic statistics", "Total-sum statistic; verify what is summed."),
    "Min": ("Traffic statistics", "Minimum statistic; verify the underlying measurement."),
    "Max": ("Traffic statistics", "Maximum statistic; verify the underlying measurement."),
    "AVG": ("Traffic statistics", "Average statistic; verify the underlying measurement."),
    "Std": ("Traffic statistics", "Standard-deviation statistic; verify the underlying measurement."),
    "Tot size": ("Packet/traffic size", "Total-size statistic; verify unit and aggregation."),
    "IAT": ("Timing", "Inter-arrival-time feature; verify unit and aggregation."),
    "Number": ("Counts", "Count feature; verify which entity is counted."),
    "Variance": ("Traffic statistics", "Variance statistic; verify the underlying measurement."),
}

def infer_value_representation(feature, observed_values, dtype_names):
    """Classify observed representation, not semantic meaning."""
    if not observed_values:
        return "Not determined"

    # Numeric 0/1 values are likely binary representations.
    numeric_values = set()
    all_numeric = True
    for value in observed_values:
        try:
            numeric_values.add(float(value))
        except (TypeError, ValueError):
            all_numeric = False
            break

    if all_numeric and numeric_values.issubset({0.0, 1.0}):
        return "Binary (observed values 0/1)"
    if not all_numeric:
        return "Text/categorical values observed"
    if len(numeric_values) <= 20:
        return "Numeric with low cardinality (possible categorical/indicator)"
    return "Numeric"

def main():
    files = sorted(DATA_DIR.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found under: {DATA_DIR.resolve()}"
        )

    print("=" * 68)
    print("FEATURE SCHEMA VERIFICATION AND FEATURE MAPPING")
    print("=" * 68)
    print(f"CSV files found: {len(files)}")

    # First file is used only as the reference schema for comparison.
    reference_columns = [
        str(c).strip() for c in pd.read_csv(files[0], nrows=0).columns
    ]
    reference_set = set(reference_columns)

    schema_rows = []
    all_feature_names = set()

    # Aggregate observed value profiles across all files, in chunks.
    profiles = {}

    for file_index, file in enumerate(files, start=1):
        try:
            columns = [
                str(c).strip() for c in pd.read_csv(file, nrows=0).columns
            ]
            col_set = set(columns)
            all_feature_names.update(columns)

            missing = sorted(reference_set - col_set)
            additional = sorted(col_set - reference_set)
            duplicates = sorted({c for c in columns if columns.count(c) > 1})

            same_names = col_set == reference_set
            same_order = columns == reference_columns
            status = (
                "PASS" if same_names and same_order and not duplicates
                else "CHECK"
            )

            schema_rows.append({
                "File": file.name,
                "Category": file.parent.name,
                "Column_Count": len(columns),
                "Same_Feature_Names": same_names,
                "Same_Column_Order": same_order,
                "Missing_Features": ", ".join(missing),
                "Additional_Features": ", ".join(additional),
                "Duplicate_Column_Names": ", ".join(duplicates),
                "Status": status
            })

            # Profile observed data types and a bounded sample of distinct values.
            for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False):
                chunk.columns = [str(c).strip() for c in chunk.columns]

                for feature in chunk.columns:
                    if feature not in profiles:
                        profiles[feature] = {
                            "dtypes": set(),
                            "values": set(),
                            "capped": False
                        }

                    profile = profiles[feature]
                    profile["dtypes"].add(str(chunk[feature].dtype))

                    if not profile["capped"]:
                        for value in chunk[feature].dropna().unique():
                            if hasattr(value, "item"):
                                value = value.item()
                            profile["values"].add(value)
                            if len(profile["values"]) >= MAX_PROFILE_VALUES:
                                profile["capped"] = True
                                break

        except Exception as error:
            schema_rows.append({
                "File": file.name,
                "Category": file.parent.name,
                "Column_Count": 0,
                "Same_Feature_Names": False,
                "Same_Column_Order": False,
                "Missing_Features": "",
                "Additional_Features": "",
                "Duplicate_Column_Names": "",
                "Status": f"ERROR: {error}"
            })

        if file_index % 10 == 0 or file_index == len(files):
            print(f"Processed {file_index}/{len(files)} files")

    # Create schema report.
    schema_df = pd.DataFrame(schema_rows)

    # Create one row per distinct feature found across the dataset.
    mapping_rows = []
    for feature in sorted(all_feature_names):
        group, description = FEATURE_MAP.get(
            feature,
            ("Unmapped", "No preliminary description available; investigate.")
        )
        profile = profiles.get(feature, {"dtypes": set(), "values": set(), "capped": False})
        observed_values = profile["values"]
        representation = infer_value_representation(
            feature, observed_values, profile["dtypes"]
        )

        mapping_rows.append({
            "Feature": feature,
            "Feature_Group": group,
            "Preliminary_Meaning": description,
            "Observed_Data_Types": ", ".join(sorted(profile["dtypes"])),
            "Observed_Value_Representation": representation,
            "Distinct_Values_Profiled": (
                f"At least {MAX_PROFILE_VALUES} (profiling cap reached)"
                if profile["capped"] else len(observed_values)
            ),
            "Example_Values": ", ".join(map(str, list(observed_values)[:10])),
            "Mapping_Status": (
                "Preliminary - verify with dataset documentation"
                if feature in FEATURE_MAP else "Needs investigation"
            )
        })

    mapping_df = pd.DataFrame(mapping_rows)

    # Summary is limited to schema and mapping only.
    passed = int((schema_df["Status"] == "PASS").sum())
    summary_df = pd.DataFrame([
        ["CSV files found", len(files)],
        ["Files passing schema and order verification", passed],
        ["Files requiring attention or with errors", len(schema_df) - passed],
        ["Reference feature count", len(reference_columns)],
        ["Distinct feature names found", len(all_feature_names)],
        ["Features with preliminary mappings", sum(f in FEATURE_MAP for f in all_feature_names)],
        ["Features needing investigation", sum(f not in FEATURE_MAP for f in all_feature_names)],
        ["Value profiling cap per feature", MAX_PROFILE_VALUES],
    ], columns=["Metric", "Value"])

    # Save CSV reports.
    schema_df.to_csv(RESULT_DIR / "schema_validation.csv", index=False)
    mapping_df.to_csv(RESULT_DIR / "feature_mapping.csv", index=False)
    summary_df.to_csv(RESULT_DIR / "schema_mapping_summary.csv", index=False)

    # Save combined Excel workbook.
    excel_path = RESULT_DIR / "schema_and_feature_mapping.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        schema_df.to_excel(writer, sheet_name="Schema Validation", index=False)
        mapping_df.to_excel(writer, sheet_name="Feature Mapping", index=False)

    print("\n" + "=" * 68)
    print("COMPLETED")
    print("=" * 68)
    print(f"Files checked: {len(schema_df)}")
    print(f"Schema PASS: {passed}")
    print(f"Files needing attention: {len(schema_df) - passed}")
    print(f"Distinct feature names: {len(all_feature_names)}")
    print("Reports saved in results/:")
    print("  - schema_validation.csv")
    print("  - feature_mapping.csv")
    print("  - schema_mapping_summary.csv")
    print("  - schema_and_feature_mapping.xlsx")
    print("\nNote: Value representation is inferred from observed values.")
    print("Feature meanings and units are preliminary, not authoritative.")
    print("=" * 68)

if __name__ == "__main__":
    main()
