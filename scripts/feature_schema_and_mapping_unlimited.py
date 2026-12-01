import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CICIoT2023: COMPLETE FEATURE SCHEMA + FEATURE MAPPING
# Exact unique-value profiling: no arbitrary cardinality cap.
# This script does NOT repeat missing/infinite/duplicate-row
# or general data-quality analysis.
# ============================================================

DATA_DIR = Path("dataset/extracted/CSV")
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000  # Controls rows loaded at once, not analytical coverage.

# Preliminary descriptions based on feature names.
# Confirm exact definitions, formulas, units and aggregation windows
# against the official CICIoT2023 documentation before publication.
FEATURE_MAP = {
    "Header_Length": ("Packet/header", "Header length; exact definition and unit need documentation verification."),
    "Protocol Type": ("Protocol", "Numeric protocol identifier or encoding; verify its encoding."),
    "Time_To_Live": ("Packet/header", "IP time-to-live (TTL) value."),
    "Rate": ("Traffic measurement", "Traffic rate; verify formula, unit and calculation window."),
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
    "IPv": ("Protocol/service indicators", "IPv-related feature; verify exact meaning and encoding."),
    "LLC": ("Protocol/service indicators", "LLC-related feature; verify exact meaning and encoding."),
    "Tot sum": ("Traffic statistics", "Total-sum statistic; verify what is summed."),
    "Min": ("Traffic statistics", "Minimum statistic; verify underlying measurement."),
    "Max": ("Traffic statistics", "Maximum statistic; verify underlying measurement."),
    "AVG": ("Traffic statistics", "Average statistic; verify underlying measurement."),
    "Std": ("Traffic statistics", "Standard-deviation statistic; verify underlying measurement."),
    "Tot size": ("Packet/traffic size", "Total-size statistic; verify unit and aggregation."),
    "IAT": ("Timing", "Inter-arrival-time feature; verify unit and aggregation."),
    "Number": ("Counts", "Count feature; verify which entity is counted."),
    "Variance": ("Traffic statistics", "Variance statistic; verify underlying measurement."),
}


def python_scalar(value):
    """Convert NumPy scalar values to ordinary Python values."""
    return value.item() if isinstance(value, np.generic) else value


def classify_observed_values(values):
    """
    Describe the observed representation using the complete exact
    distinct-value set. Does not assume that low-cardinality means
    categorical.
    """
    if not values:
        return "No non-missing values observed"

    numeric_values = set()
    all_numeric = True

    for value in values:
        try:
            numeric_values.add(float(value))
        except (TypeError, ValueError):
            all_numeric = False
            break

    if not all_numeric:
        return "Text/mixed categorical values observed"

    if numeric_values.issubset({0.0, 1.0}):
        return "Binary (all observed values are 0/1)"

    return "Numeric; inspect meaning and cardinality"


def main():
    files = sorted(DATA_DIR.rglob("*.csv"))

    print("=" * 72)
    print("COMPLETE FEATURE SCHEMA VERIFICATION AND FEATURE MAPPING")
    print("=" * 72)
    print(f"Dataset directory: {DATA_DIR.resolve()}")
    print(f"CSV files found: {len(files)}")
    print("Unique-value profiling: EXACT, with no cardinality cap.")
    print("Chunking only controls memory per read; every row is processed.")

    if not files:
        raise FileNotFoundError(f"No CSV files found under {DATA_DIR.resolve()}")

    # Use the first file's header as a reference for structural comparison.
    reference_columns = [
        str(c).strip() for c in pd.read_csv(files[0], nrows=0).columns
    ]
    reference_set = set(reference_columns)

    schema_rows = []
    all_feature_names = set()

    # Complete exact profile for every feature across all files.
    # Python sets hold every distinct observed non-missing value.
    profiles = {}

    total_rows_processed = 0

    for file_index, file in enumerate(files, start=1):
        try:
            columns = [
                str(c).strip() for c in pd.read_csv(file, nrows=0).columns
            ]
            column_set = set(columns)
            all_feature_names.update(columns)

            missing_from_file = sorted(reference_set - column_set)
            additional_in_file = sorted(column_set - reference_set)
            duplicate_names = sorted({
                name for name in columns if columns.count(name) > 1
            })

            same_names = column_set == reference_set
            same_order = columns == reference_columns
            status = (
                "PASS" if same_names and same_order and not duplicate_names
                else "CHECK"
            )

            schema_rows.append({
                "File": file.name,
                "Category": file.parent.name,
                "Path": str(file),
                "Column_Count": len(columns),
                "Same_Feature_Names": same_names,
                "Same_Column_Order": same_order,
                "Missing_Features": ", ".join(missing_from_file),
                "Additional_Features": ", ".join(additional_in_file),
                "Duplicate_Column_Names": ", ".join(duplicate_names),
                "Status": status
            })

            # Read every row in each CSV. No sampling and no value cap.
            for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False):
                chunk.columns = [str(c).strip() for c in chunk.columns]
                total_rows_processed += len(chunk)

                for feature in chunk.columns:
                    if feature not in profiles:
                        profiles[feature] = {
                            "data_types": set(),
                            "unique_values": set()
                        }

                    profile = profiles[feature]
                    profile["data_types"].add(str(chunk[feature].dtype))

                    # Exact distinct values across every row and every file.
                    for value in chunk[feature].dropna().unique():
                        profile["unique_values"].add(python_scalar(value))

        except Exception as error:
            schema_rows.append({
                "File": file.name,
                "Category": file.parent.name,
                "Path": str(file),
                "Column_Count": 0,
                "Same_Feature_Names": False,
                "Same_Column_Order": False,
                "Missing_Features": "",
                "Additional_Features": "",
                "Duplicate_Column_Names": "",
                "Status": f"ERROR: {error}"
            })
            print(f"ERROR processing {file}: {error}")

        if file_index % 10 == 0 or file_index == len(files):
            print(
                f"Processed {file_index}/{len(files)} files | "
                f"Rows processed: {total_rows_processed:,}"
            )

    # Schema validation report.
    schema_df = pd.DataFrame(schema_rows)

    # One mapping row per feature, with exact cardinality.
    mapping_rows = []
    for feature in sorted(all_feature_names):
        group, description = FEATURE_MAP.get(
            feature,
            ("Unmapped", "No preliminary description; investigate.")
        )

        profile = profiles.get(
            feature, {"data_types": set(), "unique_values": set()}
        )
        values = profile["unique_values"]

        # Full exact unique-value counts; no cap.
        # Full value lists are not placed into Excel cells because Excel
        # has a per-cell text limit. Exact values remain represented by
        # the exact count and are not truncated during calculation.
        mapping_rows.append({
            "Feature": feature,
            "Feature_Group": group,
            "Preliminary_Meaning": description,
            "Observed_Data_Types": ", ".join(sorted(profile["data_types"])),
            "Observed_Value_Representation": classify_observed_values(values),
            "Exact_Distinct_NonMissing_Values": len(values),
            "Mapping_Status": (
                "Preliminary - verify against official documentation"
                if feature in FEATURE_MAP else "Needs investigation"
            )
        })

    mapping_df = pd.DataFrame(mapping_rows)

    passed = int((schema_df["Status"] == "PASS").sum())
    failed = len(schema_df) - passed

    summary_df = pd.DataFrame([
        ["CSV files found", len(files)],
        ["Files schema-checked", len(schema_df)],
        ["Files passing schema and order verification", passed],
        ["Files requiring attention or with errors", failed],
        ["Reference feature count", len(reference_columns)],
        ["Distinct feature names found", len(all_feature_names)],
        ["Features with preliminary mappings", sum(f in FEATURE_MAP for f in all_feature_names)],
        ["Features needing investigation", sum(f not in FEATURE_MAP for f in all_feature_names)],
        ["Total rows processed", total_rows_processed],
        ["Unique-value method", "Exact distinct values; no cap or sampling"],
        ["Chunk size", CHUNK_SIZE],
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

    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETED")
    print("=" * 72)
    print(f"Files checked: {len(schema_df)}")
    print(f"Schema PASS: {passed}")
    print(f"Files requiring attention: {failed}")
    print(f"Distinct feature names: {len(all_feature_names)}")
    print(f"Rows processed: {total_rows_processed:,}")
    print("\nReports saved in results/:")
    print("  - schema_validation.csv")
    print("  - feature_mapping.csv")
    print("  - schema_mapping_summary.csv")
    print("  - schema_and_feature_mapping.xlsx")
    print("\nExact unique-value counts were calculated across all processed rows.")
    print("Feature descriptions remain preliminary pending documentation review.")
    print("=" * 72)


if __name__ == "__main__":
    main()
