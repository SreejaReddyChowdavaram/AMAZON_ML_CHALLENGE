"""
src/tfidf_retrieval.py — High-Performance Multi-Channel Candidate Retrieval.

Uses multi-key inverted index blocking + informative token scoring over
the Source-2/Source-3 pool to retrieve Top-K candidates for each Source-1
entity in minutes without memory overflow.

Channels:
  1. Name: Exact normalized compact name + sorted name tokens + rare word tokens
  2. Address: Exact normalized compact address
  3. Joint: Address number / postal code + distinctive name prefix

Run:
  python -m src.tfidf_retrieval --split train
  python -m src.tfidf_retrieval --split test
"""

import os
import time
import json
from collections import defaultdict
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACT_NORMALIZED, ARTIFACT_CANDIDATES,
    MAX_CANDIDATES, ensure_dirs,
)


def _load_normalized(split: str, source: str) -> pd.DataFrame:
    """Load a normalized parquet file."""
    path = os.path.join(ARTIFACT_NORMALIZED, f"{split}_{source}_normalized.parquet")
    return pd.read_parquet(path)


def build_and_retrieve(
    split: str = "train",
    max_candidates: int = MAX_CANDIDATES,
) -> Tuple[pd.DataFrame, dict]:
    """
    Full candidate retrieval pipeline:
    1. Loads normalized S1, S2, S3 for the specified split (train or test).
    2. Builds inverted indices over the pool (S2+S3) for name, address, and joint keys.
    3. Retrieves candidate matches for each S1 entity with rarity weighting.
    4. Saves candidates to artifacts/candidates/{split}_candidates.parquet.
    """
    ensure_dirs()
    t_start = time.time()

    # ── 1. Load normalized data ──────────────────────────────────────────
    print(f"Loading normalized data for split '{split}' ...")
    t0 = time.time()
    s1 = _load_normalized(split, "source1")
    s2 = _load_normalized(split, "source2")
    s3 = _load_normalized(split, "source3")

    pool = pd.concat([s2, s3], ignore_index=True)
    pool_ids = pool["entity_id"].values
    n_s1 = len(s1)
    n_pool = len(pool)
    print(f"  Loaded S1: {n_s1:,} | Pool (S2+S3): {n_pool:,} in {time.time()-t0:.1f}s")

    # ── 2. Word Frequencies for Rarity Scoring ───────────────────────────
    print("\nProfiling word frequencies in pool ...")
    t0 = time.time()
    word_freq = defaultdict(int)
    pool_nt = pool["name_tokens"].values
    for nt in pool_nt:
        if nt:
            for w in nt.split():
                word_freq[w] += 1
    print(f"  Unique pool words: {len(word_freq):,} ({time.time()-t0:.1f}s)")

    # Define stop/common words: appear in > 2,000 pool entities or length < 3
    COMMON_WORDS = {w for w, count in word_freq.items() if count > 2000 or len(w) < 3}
    print(f"  Informative rare words: {len(word_freq) - len(COMMON_WORDS):,} (filtered {len(COMMON_WORDS):,} common/short words)")

    # ── 3. Build Inverted Indices ────────────────────────────────────────
    print("\nBuilding multi-key inverted index over pool ...")
    t0 = time.time()
    idx_name_compact = defaultdict(list)
    idx_name_tokens = defaultdict(list)
    idx_name_compact = defaultdict(list)
    idx_name_tokens = defaultdict(list)
    idx_addr_compact = defaultdict(list)
    idx_addr_prefix = defaultdict(list)
    idx_rare_words = defaultdict(list)
    idx_joint_num = defaultdict(list)
    idx_postal_name = defaultdict(list)
    idx_num_postal = defaultdict(list)
    idx_name_prefix5 = defaultdict(list)

    pool_nc = pool["name_compact"].values
    pool_ac = pool["address_compact"].values
    pool_num = pool["address_numbers"].values
    pool_pc = pool["postal_code"].values if "postal_code" in pool.columns else np.array([""] * n_pool)

    for i in range(n_pool):
        eid = pool_ids[i]
        nc = pool_nc[i]
        if nc:
            idx_name_compact[nc].append(eid)
            if len(nc) >= 5:
                idx_name_prefix5[nc[:5]].append(eid)

        nt = pool_nt[i]
        if nt:
            idx_name_tokens[nt].append(eid)
            # Index informative words
            words = nt.split()
            for w in words:
                if w not in COMMON_WORDS:
                    idx_rare_words[w].append(eid)

            # Joint key: address number + first name word
            num = pool_num[i]
            if num and words:
                joint_key = f"{num}_{words[0]}"
                idx_joint_num[joint_key].append(eid)

        ac = pool_ac[i]
        if ac and len(ac) >= 10:
            idx_addr_compact[ac].append(eid)
            if len(ac) >= 15:
                idx_addr_prefix[ac[:15]].append(eid)

        pc = pool_pc[i]
        num = pool_num[i]
        if pc and len(pc) >= 3:
            if nc and len(nc) >= 3:
                idx_postal_name[f"{pc}_{nc[:3]}"].append(eid)
            if num:
                idx_num_postal[f"{num}_{pc}"].append(eid)

    print(f"  Inverted indices built in {time.time()-t0:.1f}s:")
    print(f"    name_compact keys:  {len(idx_name_compact):,}")
    print(f"    name_tokens keys:   {len(idx_name_tokens):,}")
    print(f"    address_compact:    {len(idx_addr_compact):,}")
    print(f"    rare_words keys:    {len(idx_rare_words):,}")
    print(f"    joint_num keys:     {len(idx_joint_num):,}")
    print(f"    postal_name keys:   {len(idx_postal_name):,}")
    print(f"    num_postal keys:    {len(idx_num_postal):,}")

    # ── 4. Retrieve Candidates for S1 ────────────────────────────────────
    print(f"\nRetrieving candidates for {n_s1:,} S1 entities ...")
    t0 = time.time()

    s1_ids = s1["entity_id"].values
    s1_nc = s1["name_compact"].values
    s1_nt = s1["name_tokens"].values
    s1_ac = s1["address_compact"].values
    s1_num = s1["address_numbers"].values
    s1_pc = s1["postal_code"].values if "postal_code" in s1.columns else np.array([""] * n_s1)

    rows = []
    log_interval = 200_000

    for i in range(n_s1):
        s1_id = s1_ids[i]

        cand_scores = defaultdict(float)
        name_cands = set()
        addr_cands = set()
        joint_cands = set()

        # Channel 1: Exact Compact Name
        nc = s1_nc[i]
        if nc and nc in idx_name_compact:
            for cid in idx_name_compact[nc]:
                cand_scores[cid] += 12.0
                name_cands.add(cid)

        # Channel 2: Exact Sorted Name Tokens
        nt = s1_nt[i]
        if nt and nt in idx_name_tokens:
            for cid in idx_name_tokens[nt]:
                cand_scores[cid] += 10.0
                name_cands.add(cid)

        # Channel 3: Informative Words
        num = s1_num[i]
        pc = s1_pc[i]
        if nt:
            words = nt.split()
            for w in words:
                if w in idx_rare_words:
                    postings = idx_rare_words[w]
                    # Score inversely with term frequency
                    w_score = max(1.5, 600.0 / (word_freq[w] + 1))
                    for cid in postings:
                        cand_scores[cid] += w_score
                        name_cands.add(cid)

            # Channel 4: Joint Key (Number + First Word)
            if num and words:
                j_key = f"{num}_{words[0]}"
                if j_key in idx_joint_num:
                    for cid in idx_joint_num[j_key]:
                        cand_scores[cid] += 8.0
                        joint_cands.add(cid)

        # Channel 5: Exact Address Compact
        ac = s1_ac[i]
        if ac and len(ac) >= 10 and ac in idx_addr_compact:
            for cid in idx_addr_compact[ac]:
                cand_scores[cid] += 11.0
                addr_cands.add(cid)

        # Channel 6: Postal Code + Name Prefix
        if pc and nc and len(nc) >= 3:
            p_key = f"{pc}_{nc[:3]}"
            if p_key in idx_postal_name:
                for cid in idx_postal_name[p_key]:
                    cand_scores[cid] += 9.0
                    joint_cands.add(cid)

        # Channel 7: Address Number + Postal Code
        if num and pc:
            np_key = f"{num}_{pc}"
            if np_key in idx_num_postal:
                for cid in idx_num_postal[np_key]:
                    cand_scores[cid] += 9.0
                    addr_cands.add(cid)

        # Channel 8: Name Prefix 5 (catches suffixes, minor typos, domain suffixes)
        if nc and len(nc) >= 5:
            pref = nc[:5]
            if pref in idx_name_prefix5:
                postings = idx_name_prefix5[pref]
                if len(postings) <= 250:
                    for cid in postings:
                        cand_scores[cid] += 6.0
                        name_cands.add(cid)

        # Channel 9: Address Prefix 15 (catches minor suite/floor address variations)
        if ac and len(ac) >= 15:
            apref = ac[:15]
            if apref in idx_addr_prefix:
                postings = idx_addr_prefix[apref]
                if len(postings) <= 200:
                    for cid in postings:
                        cand_scores[cid] += 8.0
                        addr_cands.add(cid)

        # Discard self-matches
        cand_scores.pop(s1_id, None)

        if cand_scores:
            if len(cand_scores) > max_candidates:
                top = sorted(cand_scores.items(), key=lambda x: -x[1])[:max_candidates]
                final_cands = {c for c, _ in top}
            else:
                final_cands = set(cand_scores.keys())
        else:
            final_cands = set()

        rows.append({
            "entity_id": s1_id,
            "candidate_ids": ",".join(sorted(final_cands)) if final_cands else "",
            "candidate_count": len(final_cands),
            "name_candidate_count": len(name_cands & final_cands),
            "addr_candidate_count": len(addr_cands & final_cands),
            "joint_candidate_count": len(joint_cands & final_cands),
        })

        if (i + 1) % log_interval == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"    ... processed {i + 1:,} / {n_s1:,} entities ({rate:.0f} entities/s)", flush=True)

    print(f"  Retrieval finished in {time.time()-t0:.1f}s.")

    candidates_df = pd.DataFrame(rows)

    # ── 5. Statistics & Reporting ────────────────────────────────────────
    counts = candidates_df["candidate_count"]
    stats = {
        "split": split,
        "s1_entities": n_s1,
        "pool_size": n_pool,
        "mean_candidates": round(float(counts.mean()), 1),
        "median_candidates": float(counts.median()),
        "p90_candidates": float(counts.quantile(0.90)),
        "p99_candidates": float(counts.quantile(0.99)),
        "max_candidates": int(counts.max()),
        "zero_candidates": int((counts == 0).sum()),
        "reduction_ratio": round(1.0 - counts.sum() / (n_s1 * n_pool), 6),
        "total_time_seconds": round(time.time() - t_start, 1),
    }

    print(f"\n  Candidate Retrieval Summary ({split}):")
    for k, v in stats.items():
        print(f"    {k}: {v}")

    # ── 6. Save Candidates Parquet ───────────────────────────────────────
    out_path = os.path.join(ARTIFACT_CANDIDATES, f"{split}_candidates.parquet")
    candidates_df.to_parquet(out_path, index=False)
    with open(os.path.join(ARTIFACT_CANDIDATES, f"{split}_retrieval_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Successfully saved candidates to {out_path}")

    return candidates_df, stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-Channel Candidate Retrieval")
    parser.add_argument("--split", default="train", choices=["train", "test"], help="Dataset split (train or test)")
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES, help="Max candidates per entity")
    args = parser.parse_args()

    build_and_retrieve(split=args.split, max_candidates=args.max_candidates)
