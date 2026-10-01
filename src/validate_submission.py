"""
src/validate_submission.py — Local submission validation wrapper.

Calls the official validator from student_resource/utils/validate_submission.py
and also runs additional sanity checks.

Run:  python -m src.validate_submission
"""

import os
import sys
import subprocess

from src.config import (
    REPO_ROOT, STUDENT_RESOURCE,
    OUTPUT_DIR, CANDIDATE_PAIRS_PATH, MATCHING_RESULTS_PATH,
    TEST_DIR,
)


def run_official_validator(check_ids: bool = False) -> int:
    """
    Run the official competition validator.
    
    Returns exit code (0 = PASS, 1 = FAIL).
    """
    validator = os.path.join(STUDENT_RESOURCE, "utils", "validate_submission.py")
    if not os.path.exists(validator):
        print(f"  WARNING: Official validator not found at {validator}")
        return -1

    test_dir = os.path.join(STUDENT_RESOURCE, "dataset", "test")

    cmd = [
        sys.executable,
        validator,
        "--matching", MATCHING_RESULTS_PATH,
        "--candidate", CANDIDATE_PAIRS_PATH,
        "--test-dir", test_dir,
    ]
    if check_ids:
        cmd.append("--check-ids")

    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode


def run_local_checks() -> list:
    """
    Additional sanity checks beyond the official validator.
    """
    issues = []

    # Check files exist
    if not os.path.exists(MATCHING_RESULTS_PATH):
        issues.append(f"matching_results.tsv not found: {MATCHING_RESULTS_PATH}")
        return issues

    if not os.path.exists(CANDIDATE_PAIRS_PATH):
        issues.append(f"candidate_pairs.tsv not found: {CANDIDATE_PAIRS_PATH}")

    # Check matching_results.tsv
    import pandas as pd
    try:
        df = pd.read_csv(MATCHING_RESULTS_PATH, sep="\t", dtype=str, keep_default_na=False)
    except Exception as e:
        issues.append(f"Cannot read matching_results.tsv: {e}")
        return issues

    expected_cols = ["source1_entity_id", "matched_entity_ids"]
    if list(df.columns) != expected_cols:
        issues.append(f"Wrong columns: {list(df.columns)}, expected {expected_cols}")

    # Check for duplicates
    dups = df["source1_entity_id"].duplicated().sum()
    if dups > 0:
        issues.append(f"{dups} duplicate S1 IDs in matching_results.tsv")

    # Check S1 ID format
    bad_ids = df[~df["source1_entity_id"].str.startswith("S1-")]
    if len(bad_ids) > 0:
        issues.append(f"{len(bad_ids)} non-S1 IDs in source1_entity_id column")

    # Check matched IDs
    for _, row in df.iterrows():
        matched = row["matched_entity_ids"]
        if not matched:
            continue
        ids = matched.split(",")
        for mid in ids:
            if mid.startswith("S1-"):
                issues.append(f"Self-match detected: {row['source1_entity_id']} → {mid}")
                break
            if not mid.startswith(("S2-", "S3-")):
                issues.append(f"Invalid ID prefix: {mid}")
                break
        if len(ids) != len(set(ids)):
            issues.append(f"Duplicate IDs in match list for {row['source1_entity_id']}")

    return issues


def validate():
    """Run all validation checks."""
    print("=" * 60)
    print("  SUBMISSION VALIDATION")
    print("=" * 60)

    # Local checks
    print("\n  Local checks:")
    issues = run_local_checks()
    if issues:
        for issue in issues:
            print(f"    [FAIL] {issue}")
    else:
        print("    [OK] All local checks passed")

    # Official validator
    print("\n  Official validator:")
    exit_code = run_official_validator()

    if exit_code == 0 and not issues:
        print("\n  [OK] SUBMISSION IS VALID")
    elif exit_code == -1:
        print("\n  [WARN] Could not run official validator")
    else:
        print("\n  [FAIL] SUBMISSION HAS ISSUES - fix before submitting")

    return exit_code == 0 and not issues


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
