"""
src/threshold.py — Threshold optimization for precision-first F0.5.

Searches for the best threshold on validation data, studying
conservative thresholds, score margins, and ambiguity handling.

Run:  python -m src.threshold
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Set, Tuple, List

from src.validation import f05_per_entity, evaluate_predictions
from src.config import (
    THRESHOLD_SEARCH_MIN, THRESHOLD_SEARCH_MAX, THRESHOLD_SEARCH_STEPS,
    ARTIFACT_MODELS, ensure_dirs,
)


def threshold_search(
    pairs_df: pd.DataFrame,
    scores: np.ndarray,
    ground_truth: Dict[str, Set[str]],
    entity_subset: Set[str] = None,
    min_thresh: float = THRESHOLD_SEARCH_MIN,
    max_thresh: float = THRESHOLD_SEARCH_MAX,
    n_steps: int = THRESHOLD_SEARCH_STEPS,
) -> Tuple[float, pd.DataFrame]:
    """
    Search for the optimal threshold that maximises macro F0.5 on validation.
    
    pairs_df must have columns: s1_id, cand_id
    scores: array of match scores aligned with pairs_df
    
    Returns (best_threshold, results_df with all thresholds and metrics).
    """
    thresholds = np.linspace(min_thresh, max_thresh, n_steps)
    results = []

    entities = entity_subset or set(ground_truth.keys())
    s1_ids = pairs_df["s1_id"].values
    cand_ids = pairs_df["cand_id"].values

    for thresh in thresholds:
        # Vectorized candidate selection
        mask = scores >= thresh
        selected_s1 = s1_ids[mask]
        selected_cands = cand_ids[mask]

        preds = {s1: set() for s1 in entities}
        for s1, cid in zip(selected_s1, selected_cands):
            if s1 in preds:
                preds[s1].add(cid)

        metrics = evaluate_predictions(preds, ground_truth, entities)
        metrics["threshold"] = round(float(thresh), 5)
        results.append(metrics)

    results_df = pd.DataFrame(results)
    best_idx = results_df["macro_f05"].idxmax()
    best_thresh = results_df.loc[best_idx, "threshold"]

    return best_thresh, results_df


def margin_analysis(
    pairs_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    """
    Analyse score margins between best and second-best candidates.
    
    Large margins indicate confident decisions; small margins indicate
    ambiguity that may benefit from conservative handling.
    """
    # Group by S1
    groups = {}
    for i in range(len(pairs_df)):
        s1 = pairs_df.iloc[i]["s1_id"]
        if s1 not in groups:
            groups[s1] = []
        groups[s1].append((pairs_df.iloc[i]["cand_id"], scores[i]))

    margins = []
    confident = ambiguous = no_candidate = 0

    for s1, cands in groups.items():
        cands_sorted = sorted(cands, key=lambda x: -x[1])
        above = [c for c in cands_sorted if c[1] >= threshold]

        if not above:
            no_candidate += 1
            continue

        if len(cands_sorted) >= 2:
            margin = cands_sorted[0][1] - cands_sorted[1][1]
            margins.append(margin)
            if margin > 0.3:
                confident += 1
            else:
                ambiguous += 1
        else:
            confident += 1

    margins_arr = np.array(margins) if margins else np.array([0])
    return {
        "mean_margin": round(float(margins_arr.mean()), 4),
        "median_margin": round(float(np.median(margins_arr)), 4),
        "p10_margin": round(float(np.percentile(margins_arr, 10)), 4),
        "p90_margin": round(float(np.percentile(margins_arr, 90)), 4),
        "confident_decisions": confident,
        "ambiguous_decisions": ambiguous,
        "no_candidate_decisions": no_candidate,
        "total_s1_entities": len(groups),
    }


if __name__ == "__main__":
    print("Threshold module — import and call threshold_search()")
