"""
src/blocking.py — Blocking / candidate generation strategies.

Provides exact-match blocking keys and candidate-set utilities used
before the expensive pair-wise feature computation.

Run:  python -m src.blocking  (measures exact-match baseline recall)
"""

import os
import time
import json
import pandas as pd
import numpy as np
from collections import defaultdict
from typing import Dict, Set, List, Tuple

from src.config import (
    TRAIN_GT, ARTIFACT_NORMALIZED, ARTIFACT_EDA,
    GT_S1_COL, GT_MATCH_COL, ensure_dirs,
)


def load_ground_truth(gt_path: str = TRAIN_GT) -> Dict[str, Set[str]]:
    """Load ground truth as {s1_id: set(matched_ids)} using memory-efficient streaming."""
    gt = {}
    with open(gt_path, "r", encoding="utf-8") as f:
        header = next(f)
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            s1 = parts[0]
            if len(parts) > 1 and parts[1]:
                gt[s1] = set(parts[1].split(","))
            else:
                gt[s1] = set()
    return gt


def build_exact_block_index(
    pool_df: pd.DataFrame,
    key_col: str,
) -> Dict[str, Set[str]]:
    """
    Build an inverted index: key_value → set(entity_ids).
    
    Uses direct array iteration instead of slow DataFrame.iterrows()
    for orders-of-magnitude speedup across millions of rows.
    """
    index = defaultdict(set)
    key_vals = pool_df[key_col].values
    id_vals = pool_df["entity_id"].values
    for val, eid in zip(key_vals, id_vals):
        if val:
            index[val].add(eid)
    return dict(index)


def exact_match_candidates(
    s1_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    key_cols: List[str],
) -> Dict[str, Set[str]]:
    """
    For each S1 entity, find pool entities that share any of the
    specified blocking keys (exact match).
    
    Returns {s1_id: set(candidate_ids)}.
    """
    # Build inverted indices for all key columns
    indices = {col: build_exact_block_index(pool_df, col) for col in key_cols}

    s1_ids = s1_df["entity_id"].values
    col_arrays = [s1_df[col].values for col in key_cols]
    n_rows = len(s1_df)

    candidates = {}
    for i in range(n_rows):
        s1_id = s1_ids[i]
        cands = set()
        for col_idx, col in enumerate(key_cols):
            val = col_arrays[col_idx][i]
            if val and val in indices[col]:
                cands |= indices[col][val]
        cands.discard(s1_id)
        candidates[s1_id] = cands

    return candidates


def measure_candidate_recall(
    candidates: Dict[str, Set[str]],
    ground_truth: Dict[str, Set[str]],
) -> dict:
    """
    Measure how many true matches are captured by the candidate set.
    
    Returns metrics dict with candidate_recall, precision@candidates, etc.
    """
    total_true = 0
    total_found = 0
    total_candidates = 0
    n_with_matches = 0
    n_perfect_recall = 0

    for s1_id, true_matches in ground_truth.items():
        if not true_matches:
            continue
        n_with_matches += 1
        cands = candidates.get(s1_id, set())
        total_true += len(true_matches)
        found = len(true_matches & cands)
        total_found += found
        total_candidates += len(cands)
        if found == len(true_matches):
            n_perfect_recall += 1

    recall = total_found / total_true if total_true > 0 else 0.0
    precision = total_found / total_candidates if total_candidates > 0 else 0.0

    return {
        "candidate_recall": round(recall, 4),
        "candidate_precision": round(precision, 4),
        "total_true_matches": total_true,
        "total_found": total_found,
        "total_candidates": total_candidates,
        "entities_with_matches": n_with_matches,
        "perfect_recall_entities": n_perfect_recall,
        "perfect_recall_pct": round(100.0 * n_perfect_recall / n_with_matches, 2) if n_with_matches > 0 else 0.0,
        "avg_candidates_per_entity": round(total_candidates / n_with_matches, 1) if n_with_matches > 0 else 0.0,
    }


def measure_exact_match_baselines(split: str = "train") -> dict:
    """
    EXP-001: Measure exact-match blocking on several key combinations.
    """
    ensure_dirs()
    print("Loading normalized data ...")
    s1 = pd.read_parquet(os.path.join(ARTIFACT_NORMALIZED, f"{split}_source1_normalized.parquet"))
    s2 = pd.read_parquet(os.path.join(ARTIFACT_NORMALIZED, f"{split}_source2_normalized.parquet"))
    s3 = pd.read_parquet(os.path.join(ARTIFACT_NORMALIZED, f"{split}_source3_normalized.parquet"))
    pool = pd.concat([s2, s3], ignore_index=True)

    gt = load_ground_truth()

    strategies = [
        ("exact_name_norm", ["name_norm"]),
        ("exact_address_norm", ["address_norm"]),
        ("exact_name_compact", ["name_compact"]),
        ("exact_address_compact", ["address_compact"]),
        ("exact_name_norm+country", ["name_norm", "country_norm"]),
    ]

    results = {}
    for name, keys in strategies:
        print(f"\n  Strategy: {name} (keys={keys})")
        t0 = time.time()

        if len(keys) == 1:
            cands = exact_match_candidates(s1, pool, keys)
        else:
            # Composite key: fast vectorized concatenation
            key_col = "__block_key__"
            s1_combined = s1[keys[0]].astype(str)
            pool_combined = pool[keys[0]].astype(str)
            for k in keys[1:]:
                s1_combined = s1_combined + "|" + s1[k].astype(str)
                pool_combined = pool_combined + "|" + pool[k].astype(str)
            s1[key_col] = s1_combined
            pool[key_col] = pool_combined

            cands = exact_match_candidates(s1, pool, [key_col])
            s1.drop(columns=[key_col], inplace=True)
            pool.drop(columns=[key_col], inplace=True)

        metrics = measure_candidate_recall(cands, gt)
        metrics["strategy"] = name
        metrics["keys"] = keys
        metrics["time_seconds"] = round(time.time() - t0, 1)
        results[name] = metrics
        print(f"    Candidate recall: {metrics['candidate_recall']}")
        print(f"    Avg candidates:   {metrics['avg_candidates_per_entity']}")
        print(f"    Time:             {metrics['time_seconds']}s")

    # Save
    out_path = os.path.join(ARTIFACT_EDA, "exact_match_baselines.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {out_path}")

    return results


if __name__ == "__main__":
    measure_exact_match_baselines()
