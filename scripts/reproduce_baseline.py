"""
scripts/reproduce_baseline.py — Memory-efficient reproduction of baseline retrieval.
Uses integer pool indices to reduce RAM footprint from ~7GB to <1GB.
"""

import os
import sys
import time
import json
from collections import defaultdict
import numpy as np
import pandas as pd

from src.config import ARTIFACT_NORMALIZED
from src.validation import load_ground_truth
from src.blocking import measure_candidate_recall


def main():
    print("=" * 60, flush=True)
    print("  REPRODUCING BASELINE RETRIEVAL ON FROZEN VALIDATION SAMPLE", flush=True)
    print("=" * 60, flush=True)
    t_start = time.time()

    # 1. Load ground truth & validation sample
    print("Loading validation sample & ground truth ...", flush=True)
    with open("artifacts/retrieval/validation_sample_2500.json", "r") as f:
        val_meta = json.load(f)
    val_eids = set(val_meta["entity_ids"])
    print(f"  Validation sample: {len(val_eids):,} entities", flush=True)

    gt = load_ground_truth()
    val_gt = {eid: gt.get(eid, set()) for eid in val_eids}
    total_true = sum(len(m) for m in val_gt.values())
    print(f"  Total true matches in validation sample: {total_true:,}", flush=True)

    # 2. Load normalized S1 (filtered to validation entities)
    cols = [
        "entity_id", "name_norm", "name_compact", "name_tokens",
        "address_norm", "address_compact", "address_numbers",
        "postal_code", "country_norm"
    ]
    s1 = pd.read_parquet(
        os.path.join(ARTIFACT_NORMALIZED, "train_source1_normalized.parquet"),
        columns=cols
    )
    s1_val = s1[s1["entity_id"].isin(val_eids)].copy().reset_index(drop=True)
    n_s1 = len(s1_val)
    print(f"  Loaded filtered S1: {n_s1:,} rows", flush=True)

    # 3. Load Pool (S2 + S3)
    t0 = time.time()
    s2 = pd.read_parquet(os.path.join(ARTIFACT_NORMALIZED, "train_source2_normalized.parquet"), columns=cols)
    s3 = pd.read_parquet(os.path.join(ARTIFACT_NORMALIZED, "train_source3_normalized.parquet"), columns=cols)
    pool = pd.concat([s2, s3], ignore_index=True)
    del s2, s3
    n_pool = len(pool)
    print(f"  Loaded Pool (S2+S3): {n_pool:,} rows in {time.time()-t0:.1f}s", flush=True)

    # 4. Word frequencies for pool (baseline setup)
    print("\nProfiling word frequencies in pool ...", flush=True)
    t0 = time.time()
    word_freq = defaultdict(int)
    pool_nt = pool["name_tokens"].values
    for nt in pool_nt:
        if nt:
            for w in nt.split():
                word_freq[w] += 1
    COMMON_WORDS = {w for w, count in word_freq.items() if count > 2000 or len(w) < 3}
    print(f"  Unique pool words: {len(word_freq):,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Informative rare words: {len(word_freq) - len(COMMON_WORDS):,}", flush=True)

    # 5. Build Baseline Inverted Indices (storing integer row indices i)
    print("\nBuilding baseline multi-key inverted index over pool (int indices) ...", flush=True)
    t0 = time.time()
    pool_ids = pool["entity_id"].values
    pool_nc = pool["name_compact"].values
    pool_ac = pool["address_compact"].values
    pool_num = pool["address_numbers"].values
    pool_pc = pool["postal_code"].values if "postal_code" in pool.columns else np.array([""] * n_pool)

    idx_name_compact = defaultdict(list)
    idx_name_tokens = defaultdict(list)
    idx_addr_compact = defaultdict(list)
    idx_addr_prefix = defaultdict(list)
    idx_rare_words = defaultdict(list)
    idx_joint_num = defaultdict(list)
    idx_postal_name = defaultdict(list)
    idx_num_postal = defaultdict(list)
    idx_name_prefix5 = defaultdict(list)

    for i in range(n_pool):
        nc = pool_nc[i]
        if nc:
            idx_name_compact[nc].append(i)
            if len(nc) >= 5:
                idx_name_prefix5[nc[:5]].append(i)

        nt = pool_nt[i]
        if nt:
            idx_name_tokens[nt].append(i)
            words = nt.split()
            for w in words:
                if w not in COMMON_WORDS:
                    idx_rare_words[w].append(i)

            num = pool_num[i]
            if num and words:
                idx_joint_num[f"{num}_{words[0]}"].append(i)

        ac = pool_ac[i]
        if ac and len(ac) >= 10:
            idx_addr_compact[ac].append(i)
            if len(ac) >= 15:
                idx_addr_prefix[ac[:15]].append(i)

        pc = pool_pc[i]
        num = pool_num[i]
        if pc and len(pc) >= 3:
            if nc and len(nc) >= 3:
                idx_postal_name[f"{pc}_{nc[:3]}"].append(i)
            if num:
                idx_num_postal[f"{num}_{pc}"].append(i)

    print(f"  Indices built in {time.time()-t0:.1f}s", flush=True)

    # 6. Retrieve for S1 validation entities under different K values
    s1_ids = s1_val["entity_id"].values
    s1_nc = s1_val["name_compact"].values
    s1_nt = s1_val["name_tokens"].values
    s1_ac = s1_val["address_compact"].values
    s1_num = s1_val["address_numbers"].values
    s1_pc = s1_val["postal_code"].values if "postal_code" in s1_val.columns else np.array([""] * n_s1)

    print("\nRetrieving candidates for validation set ...", flush=True)
    raw_scores = {}
    t_ret0 = time.time()
    for i in range(n_s1):
        s1_id = s1_ids[i]
        cand_scores = defaultdict(float)

        # Ch 1: Exact Name Compact
        nc = s1_nc[i]
        if nc and nc in idx_name_compact:
            for idx in idx_name_compact[nc]:
                cand_scores[idx] += 12.0

        # Ch 2: Exact Name Tokens
        nt = s1_nt[i]
        if nt and nt in idx_name_tokens:
            for idx in idx_name_tokens[nt]:
                cand_scores[idx] += 10.0

        # Ch 3: Rare Words
        num = s1_num[i]
        pc = s1_pc[i]
        if nt:
            words = nt.split()
            for w in words:
                if w in idx_rare_words:
                    w_score = max(1.5, 600.0 / (word_freq[w] + 1))
                    for idx in idx_rare_words[w]:
                        cand_scores[idx] += w_score

            # Ch 4: Joint Key
            if num and words:
                j_key = f"{num}_{words[0]}"
                if j_key in idx_joint_num:
                    for idx in idx_joint_num[j_key]:
                        cand_scores[idx] += 8.0

        # Ch 5: Exact Address Compact
        ac = s1_ac[i]
        if ac and len(ac) >= 10 and ac in idx_addr_compact:
            for idx in idx_addr_compact[ac]:
                cand_scores[idx] += 11.0

        # Ch 6: Postal + Name Prefix
        if pc and nc and len(nc) >= 3:
            p_key = f"{pc}_{nc[:3]}"
            if p_key in idx_postal_name:
                for idx in idx_postal_name[p_key]:
                    cand_scores[idx] += 9.0

        # Ch 7: Number + Postal
        if num and pc:
            np_key = f"{num}_{pc}"
            if np_key in idx_num_postal:
                for idx in idx_num_postal[np_key]:
                    cand_scores[idx] += 9.0

        # Ch 8: Name Prefix 5
        if nc and len(nc) >= 5:
            pref = nc[:5]
            if pref in idx_name_prefix5:
                postings = idx_name_prefix5[pref]
                if len(postings) <= 250:
                    for idx in postings:
                        cand_scores[idx] += 6.0

        # Ch 9: Address Prefix 15
        if ac and len(ac) >= 15:
            apref = ac[:15]
            if apref in idx_addr_prefix:
                postings = idx_addr_prefix[apref]
                if len(postings) <= 200:
                    for idx in postings:
                        cand_scores[idx] += 8.0

        raw_scores[s1_id] = cand_scores

    ret_time = time.time() - t_ret0
    print(f"  Scoring completed in {ret_time:.2f}s ({n_s1/ret_time:.0f} entities/s)", flush=True)

    baseline_results = {}
    for k in [25, 50, 75, 80, 100, 150, 200]:
        cands_dict = {}
        for s1_id, scores in raw_scores.items():
            if scores:
                if len(scores) > k:
                    top = sorted(scores.items(), key=lambda x: -x[1])[:k]
                    cands = {pool_ids[idx] for idx, _ in top}
                else:
                    cands = {pool_ids[idx] for idx in scores.keys()}
                cands.discard(s1_id)
                cands_dict[s1_id] = cands
            else:
                cands_dict[s1_id] = set()

        metrics = measure_candidate_recall(cands_dict, val_gt)
        metrics["k"] = k
        metrics["total_missed"] = metrics["total_true_matches"] - metrics["total_found"]
        metrics["runtime_seconds"] = round(ret_time, 2)
        baseline_results[f"Baseline_K{k}"] = metrics

        print(f"\n  Baseline K={k}:", flush=True)
        print(f"    Recall:     {metrics['candidate_recall']:.4f} ({metrics['candidate_recall']*100:.2f}%)", flush=True)
        print(f"    Precision:  {metrics['candidate_precision']:.4f}", flush=True)
        print(f"    Found:      {metrics['total_found']:,} / {metrics['total_true_matches']:,} (Missed: {metrics['total_missed']:,})", flush=True)
        print(f"    Avg Cands:  {metrics['avg_candidates_per_entity']}", flush=True)
        print(f"    Perfect:    {metrics['perfect_recall_pct']:.1f}%", flush=True)

    with open("artifacts/retrieval/reproduced_baseline_metrics.json", "w") as f:
        json.dump(baseline_results, f, indent=2)
    print("\nSaved artifacts/retrieval/reproduced_baseline_metrics.json", flush=True)
    print(f"Total script time: {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
