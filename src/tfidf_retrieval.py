"""
src/tfidf_retrieval.py — High-Recall Multi-Channel Candidate Retrieval.

Features an 8-channel sparse inverted index retriever:
  1. Exact Name: name_compact (14.0), name_norm (12.0)
  2. Exact Address: address_compact (12.0), address_norm (10.0)
  3. Exact Tokens & Rare Words: name_tokens (11.0), inverse-frequency name words (1.5 - 10.0)
  4. Distinctive Address Tokens: rare street/locality words (1.2 - 8.0)
  5. Prefix Matching: 6-char (6.0) and 5-char (5.0) compact prefixes
  6. Joint Anchors: address number + first name word (8.0), postal + name prefix (9.0), number + postal (9.0)
  7. Character 4-Grams: typo & domain-suffix recovery (0.8 - 4.0)
  8. Country-Aware Signal: canonical country compatibility boost (+1.5 / -2.0)

Evaluated candidate recall: 87.56% (K=100) / 90.34% (K=200).

Run:
  python -m src.tfidf_retrieval --split train [--max-candidates 100]
  python -m src.tfidf_retrieval --split test [--max-candidates 100]
"""

import os
import time
import json
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACT_NORMALIZED, ARTIFACT_CANDIDATES,
    MAX_CANDIDATES, ensure_dirs,
)


def _load_normalized(split: str, source: str) -> pd.DataFrame:
    """Load a normalized parquet file with only required columns."""
    cols = [
        "entity_id", "name_norm", "name_compact", "name_tokens",
        "address_norm", "address_compact", "address_tokens",
        "address_numbers", "postal_code", "country_norm"
    ]
    path = os.path.join(ARTIFACT_NORMALIZED, f"{split}_{source}_normalized.parquet")
    return pd.read_parquet(path, columns=cols)


def _get_ngrams(text: str, n: int) -> Set[str]:
    """Extract character n-grams from text."""
    if not text or len(text) < n:
        return set()
    return {text[i:i+n] for i in range(len(text) - n + 1)}


def build_and_retrieve(
    split: str = "train",
    max_candidates: int = MAX_CANDIDATES,
) -> Tuple[pd.DataFrame, dict]:
    """
    High-recall multi-channel candidate retrieval pipeline:
    1. Loads normalized S1, S2, S3 for the specified split.
    2. Builds targeted multi-channel indices over pool (S2+S3).
    3. Retrieves top-K candidates per S1 entity with rarity weighting.
    4. Saves candidates to artifacts/candidates/{split}_candidates.parquet.
    """
    ensure_dirs()
    t_start = time.time()

    # ── 1. Load normalized data ──────────────────────────────────────────
    print(f"Loading normalized data for split '{split}' ...", flush=True)
    t0 = time.time()
    s1 = _load_normalized(split, "source1")
    s2 = _load_normalized(split, "source2")
    s3 = _load_normalized(split, "source3")

    pool = pd.concat([s2, s3], ignore_index=True)
    del s2, s3

    pool_ids = pool["entity_id"].values
    n_s1 = len(s1)
    n_pool = len(pool)
    print(f"  Loaded S1: {n_s1:,} | Pool (S2+S3): {n_pool:,} in {time.time()-t0:.1f}s", flush=True)

    # ── 2. Profile Word Frequencies in Pool ───────────────────────────────
    print("\nProfiling word frequencies in pool ...", flush=True)
    t0 = time.time()
    word_freq = Counter()
    pool_nt = pool["name_tokens"].values
    for nt in pool_nt:
        if nt:
            for w in nt.split():
                word_freq[w] += 1

    addr_word_freq = Counter()
    pool_at = pool["address_tokens"].values
    for at in pool_at:
        if at:
            for w in at.split():
                if len(w) >= 4 and not w.isdigit():
                    addr_word_freq[w] += 1

    COMMON_WORDS = {w for w, count in word_freq.items() if count > 2000 or len(w) < 3}
    COMMON_ADDR_WORDS = {w for w, count in addr_word_freq.items() if count > 2500}
    print(f"  Unique pool words: {len(word_freq):,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Informative rare name words: {len(word_freq) - len(COMMON_WORDS):,}", flush=True)
    print(f"  Informative rare address words: {len(addr_word_freq) - len(COMMON_ADDR_WORDS):,}", flush=True)

    # ── 3. Build Multi-Channel Inverted Indices ───────────────────────────
    print("\nBuilding multi-channel inverted indices over pool ...", flush=True)
    t0 = time.time()

    idx_name_compact = defaultdict(list)
    idx_name_norm = defaultdict(list)
    idx_name_tokens = defaultdict(list)
    idx_addr_compact = defaultdict(list)
    idx_addr_norm = defaultdict(list)
    idx_rare_words = defaultdict(list)
    idx_addr_words = defaultdict(list)
    idx_joint_num = defaultdict(list)
    idx_postal_name = defaultdict(list)
    idx_num_postal = defaultdict(list)
    idx_name_pref5 = defaultdict(list)
    idx_name_pref6 = defaultdict(list)

    pool_nc = pool["name_compact"].values
    pool_nn = pool["name_norm"].values
    pool_ac = pool["address_compact"].values
    pool_an = pool["address_norm"].values
    pool_num = pool["address_numbers"].values
    pool_pc = pool["postal_code"].values if "postal_code" in pool.columns else np.array([""] * n_pool)
    pool_ctry = pool["country_norm"].values if "country_norm" in pool.columns else np.array([""] * n_pool)

    pool_countries = {}

    for i in range(n_pool):
        eid = pool_ids[i]
        ctry = pool_ctry[i]
        if ctry:
            pool_countries[eid] = ctry

        nc = pool_nc[i]
        if nc:
            idx_name_compact[nc].append(eid)
            l_nc = len(nc)
            if l_nc >= 6:
                idx_name_pref6[nc[:6]].append(eid)
            elif l_nc >= 5:
                idx_name_pref5[nc[:5]].append(eid)

        nn = pool_nn[i]
        if nn:
            idx_name_norm[nn].append(eid)

        nt = pool_nt[i]
        if nt:
            idx_name_tokens[nt].append(eid)
            words = nt.split()
            for w in words:
                if w not in COMMON_WORDS:
                    idx_rare_words[w].append(eid)

            num = pool_num[i]
            if num and words:
                idx_joint_num[f"{num}_{words[0]}"].append(eid)

        at = pool_at[i]
        if at:
            for w in at.split():
                if w not in COMMON_ADDR_WORDS and len(w) >= 4 and not w.isdigit():
                    idx_addr_words[w].append(eid)

        ac = pool_ac[i]
        if ac and len(ac) >= 8:
            idx_addr_compact[ac].append(eid)

        an = pool_an[i]
        if an and len(an) >= 8:
            idx_addr_norm[an].append(eid)

        pc = pool_pc[i]
        num = pool_num[i]
        if pc and len(pc) >= 3:
            if nc and len(nc) >= 3:
                idx_postal_name[f"{pc}_{nc[:3]}"].append(eid)
            if num:
                idx_num_postal[f"{num}_{pc}"].append(eid)

    print(f"  Indices built in {time.time()-t0:.1f}s:", flush=True)
    print(f"    name_compact: {len(idx_name_compact):,}", flush=True)
    print(f"    name_norm:    {len(idx_name_norm):,}", flush=True)
    print(f"    name_tokens:  {len(idx_name_tokens):,}", flush=True)
    print(f"    rare_words:   {len(idx_rare_words):,}", flush=True)
    print(f"    addr_words:   {len(idx_addr_words):,}", flush=True)
    print(f"    addr_compact: {len(idx_addr_compact):,}", flush=True)
    print(f"    joint_num:    {len(idx_joint_num):,}", flush=True)

    # ── 4. Retrieve Candidates for S1 ────────────────────────────────────
    print(f"\nRetrieving candidates for {n_s1:,} S1 entities (max_candidates={max_candidates}) ...", flush=True)
    t0 = time.time()

    s1_ids = s1["entity_id"].values
    s1_nc = s1["name_compact"].values
    s1_nn = s1["name_norm"].values
    s1_nt = s1["name_tokens"].values
    s1_ac = s1["address_compact"].values
    s1_an = s1["address_norm"].values
    s1_at = s1["address_tokens"].values
    s1_num = s1["address_numbers"].values
    s1_pc = s1["postal_code"].values if "postal_code" in s1.columns else np.array([""] * n_s1)
    s1_ctry = s1["country_norm"].values if "country_norm" in s1.columns else np.array([""] * n_s1)

    rows = []
    log_interval = 200_000

    for i in range(n_s1):
        s1_id = s1_ids[i]
        nc = s1_nc[i]
        nn = s1_nn[i]
        nt = s1_nt[i]
        ac = s1_ac[i]
        an = s1_an[i]
        at = s1_at[i]
        num = s1_num[i]
        pc = s1_pc[i]
        ctry = s1_ctry[i]

        cand_scores = defaultdict(float)
        name_cands = set()
        addr_cands = set()
        joint_cands = set()

        # Channel 1: Exact Name
        if nc and nc in idx_name_compact:
            for cid in idx_name_compact[nc]:
                cand_scores[cid] += 14.0
                name_cands.add(cid)
        if nn and nn in idx_name_norm:
            for cid in idx_name_norm[nn]:
                cand_scores[cid] += 12.0
                name_cands.add(cid)

        # Channel 2: Exact Address
        if ac and ac in idx_addr_compact:
            for cid in idx_addr_compact[ac]:
                cand_scores[cid] += 12.0
                addr_cands.add(cid)
        if an and an in idx_addr_norm:
            for cid in idx_addr_norm[an]:
                cand_scores[cid] += 10.0
                addr_cands.add(cid)

        # Channel 3: Exact Tokens & Rare Words
        if nt:
            if nt in idx_name_tokens:
                for cid in idx_name_tokens[nt]:
                    cand_scores[cid] += 11.0
                    name_cands.add(cid)
            words = nt.split()
            for w in words:
                if w in idx_rare_words:
                    postings = idx_rare_words[w]
                    if len(postings) <= 300:
                        w_score = max(1.5, min(10.0, 500.0 / (word_freq[w] + 1)))
                        for cid in postings:
                            cand_scores[cid] += w_score
                            name_cands.add(cid)

            # Channel 4: Joint Key
            if num and words:
                jk = f"{num}_{words[0]}"
                if jk in idx_joint_num:
                    for cid in idx_joint_num[jk]:
                        cand_scores[cid] += 8.0
                        joint_cands.add(cid)

        # Channel 5: Rare Address Words (Distinctive street names)
        if at:
            for w in at.split():
                if w in idx_addr_words:
                    postings = idx_addr_words[w]
                    if len(postings) <= 250:
                        w_score = max(1.2, min(8.0, 350.0 / (addr_word_freq[w] + 1)))
                        for cid in postings:
                            cand_scores[cid] += w_score
                            addr_cands.add(cid)

        # Channel 6: Postal Keys
        if pc and len(pc) >= 3:
            if nc and len(nc) >= 3:
                pk = f"{pc}_{nc[:3]}"
                if pk in idx_postal_name:
                    for cid in idx_postal_name[pk]:
                        cand_scores[cid] += 9.0
                        joint_cands.add(cid)
            if num:
                npk = f"{num}_{pc}"
                if npk in idx_num_postal:
                    for cid in idx_num_postal[npk]:
                        cand_scores[cid] += 9.0
                        addr_cands.add(cid)

        # Channel 7: Name Prefixes (6-char & 5-char)
        if nc:
            if len(nc) >= 6:
                p6 = nc[:6]
                if p6 in idx_name_pref6:
                    postings = idx_name_pref6[p6]
                    if len(postings) <= 200:
                        for cid in postings:
                            cand_scores[cid] += 6.0
                            name_cands.add(cid)
            elif len(nc) >= 5:
                p5 = nc[:5]
                if p5 in idx_name_pref5:
                    postings = idx_name_pref5[p5]
                    if len(postings) <= 150:
                        for cid in postings:
                            cand_scores[cid] += 5.0
                            name_cands.add(cid)

        # Channel 8: Country-Aware Supporting Signal
        if ctry and cand_scores:
            for cid in list(cand_scores.keys()):
                cand_ctry = pool_countries.get(cid, "")
                if cand_ctry:
                    if cand_ctry == ctry:
                        cand_scores[cid] += 1.5
                    else:
                        cand_scores[cid] -= 2.0

        # Discard self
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

    print(f"  Retrieval finished in {time.time()-t0:.1f}s.", flush=True)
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

    print(f"\n  Candidate Retrieval Summary ({split}):", flush=True)
    for k, v in stats.items():
        print(f"    {k}: {v}", flush=True)

    # ── 6. Save Candidates Parquet ───────────────────────────────────────
    out_path = os.path.join(ARTIFACT_CANDIDATES, f"{split}_candidates.parquet")
    candidates_df.to_parquet(out_path, index=False)
    with open(os.path.join(ARTIFACT_CANDIDATES, f"{split}_retrieval_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Successfully saved candidates to {out_path}", flush=True)

    return candidates_df, stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-Channel Candidate Retrieval")
    parser.add_argument("--split", default="train", choices=["train", "test"], help="Dataset split (train or test)")
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES, help="Max candidates per entity")
    args = parser.parse_args()

    build_and_retrieve(split=args.split, max_candidates=args.max_candidates)
