"""
src/submission.py — Generate TSV submission files.

Writes output/matching_results.tsv and output/candidate_pairs.tsv
in the exact format required by the competition.

Run:  python -m src.submission  (after inference has run)
"""

import os
import pandas as pd
from typing import Dict, Set, List

from src.config import (
    OUTPUT_DIR, CANDIDATE_PAIRS_PATH, MATCHING_RESULTS_PATH,
    ensure_dirs,
)


def write_submission(
    predictions: Dict[str, Set[str]],
    candidates: Dict[str, List[str]],
    all_s1_ids: List[str],
):
    """
    Write both submission files:
    
    matching_results.tsv:
      source1_entity_id\tmatched_entity_ids
      S1-00001\tS2-00047,S2-00193,S3-00812
      S1-00002\t
      
    candidate_pairs.tsv:
      source1_entity_id\tcandidate_entity_ids
      S1-00001\tS2-00047,S2-00193,S3-00812,S3-00999
      S1-00002\t
    
    Rules enforced:
    - Every S1 entity appears exactly once
    - No duplicate IDs within a list
    - No S1 self-matches
    - Only S2/S3 IDs
    - Tab-separated
    - Empty string for singletons (not NaN)
    """
    ensure_dirs()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- matching_results.tsv ---
    match_rows = []
    seen_s1 = set()
    for s1_id in all_s1_ids:
        if s1_id in seen_s1:
            continue
        seen_s1.add(s1_id)

        matched = predictions.get(s1_id, set())
        # Filter: only S2/S3, no duplicates, no self-matches
        valid = sorted({
            m for m in matched
            if (m.startswith("S2-") or m.startswith("S3-"))
            and m != s1_id
        })
        match_rows.append({
            "source1_entity_id": s1_id,
            "matched_entity_ids": ",".join(valid),
        })

    match_df = pd.DataFrame(match_rows)
    match_df.to_csv(MATCHING_RESULTS_PATH, sep="\t", index=False)
    print(f"  Wrote {len(match_df):,} rows to {MATCHING_RESULTS_PATH}")

    n_matched = (match_df["matched_entity_ids"] != "").sum()
    n_empty = (match_df["matched_entity_ids"] == "").sum()
    print(f"    Matched: {n_matched:,}  Singletons: {n_empty:,}")

    # --- candidate_pairs.tsv ---
    cand_rows = []
    seen_s1 = set()
    for s1_id in all_s1_ids:
        if s1_id in seen_s1:
            continue
        seen_s1.add(s1_id)

        cands = candidates.get(s1_id, [])
        # Filter: only S2/S3, no duplicates, no self-matches
        valid = sorted({
            c for c in cands
            if (c.startswith("S2-") or c.startswith("S3-"))
            and c != s1_id
        })
        cand_rows.append({
            "source1_entity_id": s1_id,
            "candidate_entity_ids": ",".join(valid),
        })

    cand_df = pd.DataFrame(cand_rows)
    cand_df.to_csv(CANDIDATE_PAIRS_PATH, sep="\t", index=False)
    print(f"  Wrote {len(cand_df):,} rows to {CANDIDATE_PAIRS_PATH}")

    # --- Sanity check: all matches are in candidates ---
    n_violations = 0
    for _, mrow in match_df.iterrows():
        s1 = mrow["source1_entity_id"]
        if not mrow["matched_entity_ids"]:
            continue
        matched_ids = set(mrow["matched_entity_ids"].split(","))
        cand_row = cand_df[cand_df["source1_entity_id"] == s1]
        if len(cand_row) == 0:
            n_violations += len(matched_ids)
            continue
        cand_ids_str = cand_row.iloc[0]["candidate_entity_ids"]
        cand_ids = set(cand_ids_str.split(",")) if cand_ids_str else set()
        missing = matched_ids - cand_ids
        n_violations += len(missing)

    if n_violations > 0:
        print(f"  WARNING: {n_violations} matched IDs not found in candidates!")
    else:
        print("  [OK] All matched IDs are present in candidates.")


if __name__ == "__main__":
    print("submission.py — call write_submission() after inference")
