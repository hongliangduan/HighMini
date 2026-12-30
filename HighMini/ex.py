#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read a txt file containing lines like:
peptide: QKFYHCIH, plddt: 39.7236, iptm: 0.52, ipae: 0.0824

For every 30 valid records, select the record with the highest iptm
and save the selected records to a CSV file.

Usage:
    python extract_max_iptm_per30.py input.txt output.csv

Example:
    python /home/fuxin/lab/css/ex.py /home/fuxin/lab/css/high_plddt.txt 4apo.csv
"""

import csv
import re
import sys
from pathlib import Path


LINE_PATTERN = re.compile(
    r"peptide:\s*(?P<peptide>[^,]+),\s*"
    r"plddt:\s*(?P<plddt>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*"
    r"iptm:\s*(?P<iptm>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?),\s*"
    r"ipae:\s*(?P<ipae>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)


def parse_line(line: str, line_number: int):
    """Parse one line and return a dict, or None if the line is invalid."""
    match = LINE_PATTERN.search(line.strip())
    if not match:
        return None

    return {
        "line_number": line_number,
        "peptide": match.group("peptide").strip(),
        "plddt": float(match.group("plddt")),
        "iptm": float(match.group("iptm")),
        "ipae": float(match.group("ipae")),
    }


def read_records(txt_path: Path):
    """Read all valid records from txt file."""
    records = []
    with txt_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            record = parse_line(line, line_number)
            if record is not None:
                records.append(record)
    return records


def select_max_iptm_per_group(records, group_size=20):
    """Select the max-iptm record in every group_size records."""
    selected = []

    for group_index, start in enumerate(range(0, len(records), group_size), start=1):
        group = records[start:start + group_size]
        if not group:
            continue

        best = max(group, key=lambda x: x["iptm"])
        best = best.copy()
        best["group_index"] = group_index
        best["group_start_record"] = start + 1
        best["group_end_record"] = start + len(group)
        best["group_size"] = len(group)
        selected.append(best)

    return selected


def save_csv(selected_records, csv_path: Path):
    """Save selected records to CSV."""
    fieldnames = [
        "group_index",
        "group_start_record",
        "group_end_record",
        "group_size",
        "line_number",
        "peptide",
        "plddt",
        "iptm",
        "ipae",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected_records)


def main():
    if len(sys.argv) != 3:
        print("Usage: python extract_max_iptm_per30.py input.txt output.csv")
        sys.exit(1)

    txt_path = Path(sys.argv[1])
    csv_path = Path(sys.argv[2])

    if not txt_path.exists():
        raise FileNotFoundError(f"Input txt file not found: {txt_path}")

    records = read_records(txt_path)
    if not records:
        raise ValueError("No valid records were found in the input txt file.")

    selected_records = select_max_iptm_per_group(records, group_size=20)
    save_csv(selected_records, csv_path)

    print(f"Valid records read: {len(records)}")
    print(f"Groups processed: {len(selected_records)}")
    print(f"CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
