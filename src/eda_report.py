"""
src/eda_report.py — Comprehensive EDA for the Amazon ML Challenge 2026.

Produces a detailed profile of every source file and saves artefacts to
artifacts/eda/.  Designed to run in reasonable time on multi-million-row
TSVs by using chunked reads and sampling where necessary.

Run:  python -m src.eda_report
"""

import os
import json
import time
import pandas as pd
import numpy as np
from collections import Counter

from src.config import (
    TRAIN_S1, TRAIN_S2, TRAIN_S3, TRAIN_GT,
    TEST_S1, TEST_S2, TEST_S3,
    ENTITY_ID, BUSINESS_NAME, BUSINESS_ADDRESS, COUNTRY,
    GT_S1_COL, GT_MATCH_COL,
    ARTIFACT_EDA, CHUNK_SIZE, ensure_dirs,
)


def _load_source(path: str) -> pd.DataFrame:
    """Load a source TSV with proper types."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def profile_source(path: str, label: str) -> dict:
    """Profile a single source file and return a stats dict."""
    print(f"\n  Profiling {label} ...")
    t0 = time.time()
    df = _load_source(path)
    elapsed = time.time() - t0
    print(f"    Loaded {len(df):,} rows in {elapsed:.1f}s")

    stats = {
        "file": os.path.basename(path),
        "rows": len(df),
        "columns": list(df.columns),
    }

    # --- Per-column stats ---
    col_stats = {}
    for col in df.columns:
        s = df[col]
        missing = (s == "").sum() + s.isna().sum()
        col_stats[col] = {
            "missing_pct": round(100.0 * missing / len(df), 2),
            "unique": int(s.nunique()),
            "empty_strings": int((s == "").sum()),
        }
    stats["columns_detail"] = col_stats

    # --- Duplicate rows ---
    dup_rows = df.duplicated().sum()
    stats["duplicate_rows"] = int(dup_rows)

    # --- Duplicate entity IDs ---
    if ENTITY_ID in df.columns:
        dup_ids = df[ENTITY_ID].duplicated().sum()
        stats["duplicate_entity_ids"] = int(dup_ids)

    # --- Duplicate business names ---
    if BUSINESS_NAME in df.columns:
        name_lower = df[BUSINESS_NAME].str.lower().str.strip()
        dup_names = name_lower.duplicated().sum()
        stats["duplicate_business_names_ci"] = int(dup_names)

        # Name length stats
        name_lens = df[BUSINESS_NAME].str.len()
        stats["name_length"] = {
            "mean": round(float(name_lens.mean()), 1),
            "median": float(name_lens.median()),
            "min": int(name_lens.min()),
            "max": int(name_lens.max()),
            "p25": float(name_lens.quantile(0.25)),
            "p75": float(name_lens.quantile(0.75)),
            "p99": float(name_lens.quantile(0.99)),
        }

    # --- Duplicate addresses ---
    if BUSINESS_ADDRESS in df.columns:
        addr_lower = df[BUSINESS_ADDRESS].str.lower().str.strip()
        dup_addrs = addr_lower.duplicated().sum()
        stats["duplicate_business_addresses_ci"] = int(dup_addrs)

        addr_lens = df[BUSINESS_ADDRESS].str.len()
        stats["address_length"] = {
            "mean": round(float(addr_lens.mean()), 1),
            "median": float(addr_lens.median()),
            "min": int(addr_lens.min()),
            "max": int(addr_lens.max()),
            "p25": float(addr_lens.quantile(0.25)),
            "p75": float(addr_lens.quantile(0.75)),
            "p99": float(addr_lens.quantile(0.99)),
        }

    # --- Country frequency ---
    if COUNTRY in df.columns:
        country_freq = df[COUNTRY].value_counts().to_dict()
        stats["country_frequency"] = country_freq

    # --- ID prefix distribution ---
    if ENTITY_ID in df.columns:
        prefixes = df[ENTITY_ID].str[:3].value_counts().to_dict()
        stats["id_prefix_distribution"] = prefixes

    return stats


def profile_ground_truth(path: str) -> dict:
    """Profile the ground truth file."""
    print("\n  Profiling ground truth ...")
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    stats = {
        "file": os.path.basename(path),
        "rows": len(df),
        "columns": list(df.columns),
    }

    # Match count distribution
    match_counts = df[GT_MATCH_COL].apply(
        lambda x: len(x.split(",")) if x.strip() else 0
    )
    stats["match_count_distribution"] = match_counts.value_counts().sort_index().to_dict()
    stats["singleton_count"] = int((match_counts == 0).sum())
    stats["singleton_pct"] = round(100.0 * (match_counts == 0).sum() / len(df), 2)
    stats["mean_matches"] = round(float(match_counts.mean()), 2)
    stats["max_matches"] = int(match_counts.max())
    stats["total_match_pairs"] = int(match_counts.sum())

    # Check which sources appear in matches
    all_matches = []
    for val in df[GT_MATCH_COL]:
        if val.strip():
            all_matches.extend(val.split(","))
    prefix_counts = Counter(m[:3] for m in all_matches)
    stats["match_source_distribution"] = dict(prefix_counts)

    return stats


def compute_cross_source_overlaps(
    s1_path: str, s2_path: str, s3_path: str, label: str
) -> dict:
    """Compute normalized name/address overlaps across sources."""
    print(f"\n  Computing cross-source overlaps ({label}) ...")

    def _load_normalized_set(path, col):
        df = pd.read_csv(path, sep="\t", dtype=str, usecols=[col], keep_default_na=False)
        return set(df[col].str.lower().str.strip())

    s1_names = _load_normalized_set(s1_path, BUSINESS_NAME)
    s2_names = _load_normalized_set(s2_path, BUSINESS_NAME)
    s3_names = _load_normalized_set(s3_path, BUSINESS_NAME)

    s1_addrs = _load_normalized_set(s1_path, BUSINESS_ADDRESS)
    s2_addrs = _load_normalized_set(s2_path, BUSINESS_ADDRESS)
    s3_addrs = _load_normalized_set(s3_path, BUSINESS_ADDRESS)

    return {
        "name_s1_s2_overlap": len(s1_names & s2_names),
        "name_s1_s3_overlap": len(s1_names & s3_names),
        "name_s2_s3_overlap": len(s2_names & s3_names),
        "addr_s1_s2_overlap": len(s1_addrs & s2_addrs),
        "addr_s1_s3_overlap": len(s1_addrs & s3_addrs),
        "addr_s2_s3_overlap": len(s2_addrs & s3_addrs),
        "s1_unique_names": len(s1_names),
        "s2_unique_names": len(s2_names),
        "s3_unique_names": len(s3_names),
        "s1_unique_addrs": len(s1_addrs),
        "s2_unique_addrs": len(s2_addrs),
        "s3_unique_addrs": len(s3_addrs),
    }


def run_eda():
    """Run the full EDA pipeline and save results."""
    ensure_dirs()
    t_start = time.time()

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # --- Profile each source ---
    print("=" * 60)
    print("  TRAINING SET PROFILES")
    print("=" * 60)
    report["train_source1"] = profile_source(TRAIN_S1, "train_source1")
    report["train_source2"] = profile_source(TRAIN_S2, "train_source2")
    report["train_source3"] = profile_source(TRAIN_S3, "train_source3")
    report["train_ground_truth"] = profile_ground_truth(TRAIN_GT)

    print("\n" + "=" * 60)
    print("  TEST SET PROFILES")
    print("=" * 60)
    report["test_source1"] = profile_source(TEST_S1, "test_source1")
    report["test_source2"] = profile_source(TEST_S2, "test_source2")
    report["test_source3"] = profile_source(TEST_S3, "test_source3")

    # --- Cross-source overlaps ---
    print("\n" + "=" * 60)
    print("  CROSS-SOURCE OVERLAPS")
    print("=" * 60)
    report["train_overlaps"] = compute_cross_source_overlaps(
        TRAIN_S1, TRAIN_S2, TRAIN_S3, "train"
    )
    report["test_overlaps"] = compute_cross_source_overlaps(
        TEST_S1, TEST_S2, TEST_S3, "test"
    )

    # --- Train vs Test distribution comparison ---
    print("\n  Comparing train vs test distributions ...")
    report["train_vs_test"] = {
        "train_s1_rows": report["train_source1"]["rows"],
        "test_s1_rows": report["test_source1"]["rows"],
        "train_s2_rows": report["train_source2"]["rows"],
        "test_s2_rows": report["test_source2"]["rows"],
        "train_s3_rows": report["train_source3"]["rows"],
        "test_s3_rows": report["test_source3"]["rows"],
        "train_countries": list(report["train_source1"].get("country_frequency", {}).keys()),
        "test_countries": list(report["test_source1"].get("country_frequency", {}).keys()),
    }

    elapsed = time.time() - t_start
    report["total_eda_time_seconds"] = round(elapsed, 1)

    # --- Save ---
    out_path = os.path.join(ARTIFACT_EDA, "eda_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  EDA report saved to {out_path}")
    print(f"  Total EDA time: {elapsed:.1f}s")

    # --- Print summary to console ---
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    gt = report["train_ground_truth"]
    print(f"  Train S1 entities:     {report['train_source1']['rows']:>12,}")
    print(f"  Train S2 entities:     {report['train_source2']['rows']:>12,}")
    print(f"  Train S3 entities:     {report['train_source3']['rows']:>12,}")
    print(f"  Test  S1 entities:     {report['test_source1']['rows']:>12,}")
    print(f"  Test  S2 entities:     {report['test_source2']['rows']:>12,}")
    print(f"  Test  S3 entities:     {report['test_source3']['rows']:>12,}")
    print(f"  Ground truth rows:     {gt['rows']:>12,}")
    print(f"  Singletons (no match): {gt['singleton_count']:>12,} ({gt['singleton_pct']}%)")
    print(f"  Mean matches per S1:   {gt['mean_matches']:>12}")
    print(f"  Max matches per S1:    {gt['max_matches']:>12}")

    return report


if __name__ == "__main__":
    run_eda()
