"""
src/validation.py — Leakage-aware validation split and F0.5 evaluation.

The official metric is macro F0.5 per Source-1 entity.

Run:  python -m src.validation
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Set, Tuple, List
from collections import defaultdict

from src.config import (
    TRAIN_GT, ARTIFACT_EDA, GT_S1_COL, GT_MATCH_COL,
    VAL_SPLIT_RATIO, RANDOM_SEED, ensure_dirs,
)


def load_ground_truth(path: str = TRAIN_GT) -> Dict[str, Set[str]]:
    """Load ground truth as {s1_id: set(matched_ids)} using streaming reader for memory efficiency."""
    gt = {}
    with open(path, "r", encoding="utf-8") as f:
        header = next(f)
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            s1 = parts[0]
            if len(parts) > 1 and parts[1]:
                gt[s1] = set(parts[1].split(","))
            else:
                gt[s1] = set()
    return gt


def create_validation_split(
    ground_truth: Dict[str, Set[str]],
    val_ratio: float = VAL_SPLIT_RATIO,
    seed: int = RANDOM_SEED,
) -> Tuple[Set[str], Set[str]]:
    """
    Create a leakage-aware train/val split of S1 entities.
    
    Strategy: split by S1 entity_id.  Since each S1 entity has its own
    set of matches, there is no entity leakage across splits as long as
    we split at the S1 level (not at the pair level).
    
    We also ensure proportional representation of singletons vs. matched.
    
    Returns (train_s1_ids, val_s1_ids).
    """
    rng = np.random.RandomState(seed)

    # Separate singletons from matched entities
    singletons = [s1 for s1, matches in ground_truth.items() if not matches]
    matched = [s1 for s1, matches in ground_truth.items() if matches]

    rng.shuffle(singletons)
    rng.shuffle(matched)

    n_val_sing = int(len(singletons) * val_ratio)
    n_val_match = int(len(matched) * val_ratio)

    val_s1 = set(singletons[:n_val_sing]) | set(matched[:n_val_match])
    train_s1 = set(singletons[n_val_sing:]) | set(matched[n_val_match:])

    return train_s1, val_s1


def f05_per_entity(
    predicted: Set[str],
    truth: Set[str],
) -> float:
    """
    Compute F0.5 for a single Source-1 entity.
    
    Singleton handling (from problem statement):
    - True=∅, Pred=∅ → F0.5 = 1.0  (correctly identified singleton)
    - True=∅, Pred≠∅ → F0.5 = 0.0  (false merge)
    - True≠∅, Pred=∅ → F0.5 = 0.0  (missed all matches)
    """
    if not truth and not predicted:
        return 1.0
    if not truth and predicted:
        return 0.0
    if truth and not predicted:
        return 0.0

    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        return 0.0

    f05 = (1.25 * precision * recall) / (0.25 * precision + recall)
    return f05


def evaluate_predictions(
    predictions: Dict[str, Set[str]],
    ground_truth: Dict[str, Set[str]],
    entity_subset: Set[str] = None,
) -> dict:
    """
    Compute macro F0.5 and detailed metrics over a set of S1 entities.
    
    predictions:  {s1_id: set(predicted_match_ids)}
    ground_truth: {s1_id: set(true_match_ids)}
    entity_subset: if provided, only evaluate these S1 entities
    """
    entities = entity_subset or set(ground_truth.keys())

    f05_scores = []
    total_tp = total_fp = total_fn = 0
    singleton_correct = singleton_total = 0
    false_merges = 0

    for s1_id in entities:
        truth = ground_truth.get(s1_id, set())
        pred = predictions.get(s1_id, set())

        f05 = f05_per_entity(pred, truth)
        f05_scores.append(f05)

        tp = len(pred & truth)
        fp = len(pred - truth)
        fn = len(truth - pred)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        if not truth:
            singleton_total += 1
            if not pred:
                singleton_correct += 1
            else:
                false_merges += 1

    macro_f05 = float(np.mean(f05_scores)) if f05_scores else 0.0
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f05 = (1.25 * micro_precision * micro_recall) / (0.25 * micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

    return {
        "macro_f05": round(macro_f05, 4),
        "micro_f05": round(micro_f05, 4),
        "micro_precision": round(micro_precision, 4),
        "micro_recall": round(micro_recall, 4),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "n_entities": len(entities),
        "singleton_total": singleton_total,
        "singleton_correct": singleton_correct,
        "singleton_accuracy": round(singleton_correct / singleton_total, 4) if singleton_total > 0 else 0.0,
        "false_merge_count": false_merges,
        "false_merge_rate": round(false_merges / singleton_total, 4) if singleton_total > 0 else 0.0,
        "mean_f05_per_entity": round(float(np.mean(f05_scores)), 4),
        "median_f05_per_entity": round(float(np.median(f05_scores)), 4),
    }


if __name__ == "__main__":
    ensure_dirs()
    print("Loading ground truth ...")
    gt = load_ground_truth()
    print(f"  Total S1 entities: {len(gt):,}")

    singletons = sum(1 for v in gt.values() if not v)
    matched = sum(1 for v in gt.values() if v)
    print(f"  Singletons: {singletons:,}")
    print(f"  With matches: {matched:,}")

    train_ids, val_ids = create_validation_split(gt)
    print(f"\n  Train split: {len(train_ids):,}")
    print(f"  Val split:   {len(val_ids):,}")

    # Evaluate a dummy "predict empty for everyone" baseline
    empty_preds = {s1: set() for s1 in gt}
    metrics = evaluate_predictions(empty_preds, gt, val_ids)
    print(f"\n  Empty-prediction baseline (val):")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
