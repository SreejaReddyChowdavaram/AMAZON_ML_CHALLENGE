"""
src/inspect_data.py — Quick data forensics: schema, dtypes, sample rows, sizes.

Run:  python -m src.inspect_data
"""

import os
import sys
import pandas as pd

from src.config import (
    TRAIN_S1, TRAIN_S2, TRAIN_S3, TRAIN_GT,
    TEST_S1, TEST_S2, TEST_S3,
    ARTIFACT_EDA, ensure_dirs,
)


def inspect_file(path: str, nrows: int = 5) -> dict:
    """Return a dict of basic statistics for a TSV file."""
    basename = os.path.basename(path)
    size_mb = os.path.getsize(path) / (1024 * 1024)

    df = pd.read_csv(path, sep="\t", nrows=nrows)
    # Count total rows efficiently (without loading full file)
    total_rows = sum(1 for _ in open(path, encoding="utf-8")) - 1

    info = {
        "file": basename,
        "size_mb": round(size_mb, 1),
        "total_rows": total_rows,
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "sample_values": {col: list(df[col].head(3)) for col in df.columns},
    }
    return info


def inspect_all():
    """Inspect all data files and print a summary."""
    ensure_dirs()

    files = {
        "train_source1": TRAIN_S1,
        "train_source2": TRAIN_S2,
        "train_source3": TRAIN_S3,
        "train_ground_truth": TRAIN_GT,
        "test_source1": TEST_S1,
        "test_source2": TEST_S2,
        "test_source3": TEST_S3,
    }

    results = {}
    for name, path in files.items():
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        if not os.path.exists(path):
            print(f"  *** FILE NOT FOUND: {path}")
            continue
        info = inspect_file(path)
        results[name] = info
        print(f"  Path:    {path}")
        print(f"  Size:    {info['size_mb']} MB")
        print(f"  Rows:    {info['total_rows']:,}")
        print(f"  Columns: {info['columns']}")
        print(f"  Dtypes:  {info['dtypes']}")
        for col, vals in info["sample_values"].items():
            print(f"  {col}: {vals}")

    # Save raw inspection
    import json
    out_path = os.path.join(ARTIFACT_EDA, "data_inspection.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nInspection saved to {out_path}")

    return results


if __name__ == "__main__":
    inspect_all()
