"""
scripts/experiment_retrieval.py — High-Recall Multi-Channel Candidate Retrieval Experiments.

Evaluates:
  1. Exact Name (name_norm, name_compact)
  2. Exact Address (address_norm, address_compact)
  3. Character N-Gram Name Retrieval (3-grams, 4-grams, 5-grams via sparse indexing)
  4. Character N-Gram Address Retrieval (address variations)
  5. Token Retrieval (name_tokens + distinctive address_tokens)
  6. Prefix Retrieval (name_compact prefixes 4, 5, 6)
  7. Postal / Address Number Retrieval (joint keys)
  8. Country-Aware Signal (supporting weight)

Evaluates K in [25, 50, 75, 100, 150, 200].
"""

import os
import sys
import time
import json
from collections import defaultdict, Counter
from typing import Dict, Set, List, Tuple
import numpy as np
import pandas as pd

from src.config import ARTIFACT_NORMALIZED
from src.validation import load_ground_truth
from src.blocking import measure_candidate_recall


def get_ngrams(text: str, n: int) -> Set[str]:
    """Extract character n-grams from text."""
    if not text or len(text) < n:
        return set()
    return {text[i:i+n] for i in range(len(text) - n + 1)}


def run_experiments():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("  HIGH-RECALL MULTI-CHANNEL CANDIDATE RETRIEVAL EXPERIMENTS", flush=True)
    print("=" * 70, flush=True)

    # ── 1. Load Validation Sample & Ground Truth ─────────────────────────
    with open("artifacts/retrieval/validation_sample_2500.json", "r") as f:
        val_meta = json.load(f)
    val_eids = set(val_meta["entity_ids"])
    print(f"Validation entities: {len(val_eids):,}", flush=True)

    gt = load_ground_truth()
    val_gt = {eid: gt.get(eid, set()) for eid in val_eids}
    total_true = sum(len(m) for m in val_gt.values())
    print(f"Total true matches: {total_true:,}", flush=True)

    # ── 2. Load Normalized S1 ────────────────────────────────────────────
    cols = [
        "entity_id", "name_norm", "name_compact", "name_tokens",
        "address_norm", "address_compact", "address_tokens",
        "address_numbers", "postal_code", "country_norm"
    ]
    s1 = pd.read_parquet(
        os.path.join(ARTIFACT_NORMALIZED, "train_source1_normalized.parquet"),
        columns=cols
    )
    s1_val = s1[s1["entity_id"].isin(val_eids)].copy().reset_index(drop=True)
    n_s1 = len(s1_val)
    print(f"Loaded S1 validation: {n_s1:,} rows", flush=True)

    # ── 3. Target Query Keys for S1 ──────────────────────────────────────
    print("Extracting query targets from S1 ...", flush=True)
    target_name_compact = set(s1_val["name_compact"].dropna()) - {""}
    target_name_norm = set(s1_val["name_norm"].dropna()) - {""}
    target_name_tokens = set(s1_val["name_tokens"].dropna()) - {""}
    target_addr_compact = {a for a in s1_val["address_compact"].dropna() if len(a) >= 8}
    target_addr_norm = {a for a in s1_val["address_norm"].dropna() if len(a) >= 8}

    # Prefixes (length 4, 5, 6)
    target_pref4 = {nc[:4] for nc in target_name_compact if len(nc) >= 4}
    target_pref5 = {nc[:5] for nc in target_name_compact if len(nc) >= 5}
    target_pref6 = {nc[:6] for nc in target_name_compact if len(nc) >= 6}

    # Joint keys
    target_joint_num = set()
    target_postal_name = set()
    target_num_postal = set()
    for _, row in s1_val.iterrows():
        num = row["address_numbers"]
        pc = row["postal_code"]
        nt = row["name_tokens"]
        nc = row["name_compact"]
        if num and nt:
            words = nt.split()
            if words:
                target_joint_num.add(f"{num}_{words[0]}")
        if pc and len(pc) >= 3 and nc and len(nc) >= 3:
            target_postal_name.add(f"{pc}_{nc[:3]}")
        if num and pc:
            target_num_postal.add(f"{num}_{pc}")

    # Name tokens & rare words
    target_words = set()
    for nt in target_name_tokens:
        for w in nt.split():
            if len(w) >= 3:
                target_words.add(w)

    # Address tokens
    target_addr_words = set()
    for at in s1_val["address_tokens"].dropna():
        for w in at.split():
            if len(w) >= 4 and not w.isdigit():
                target_addr_words.add(w)

    # Character n-grams (3, 4, 5) for name_compact
    target_char_3grams = set()
    target_char_4grams = set()
    target_char_5grams = set()
    for nc in target_name_compact:
        target_char_3grams |= get_ngrams(nc, 3)
        target_char_4grams |= get_ngrams(nc, 4)
        target_char_5grams |= get_ngrams(nc, 5)

    # Character n-grams (4, 5) for address_compact
    target_addr_4grams = set()
    target_addr_5grams = set()
    for ac in target_addr_compact:
        target_addr_4grams |= get_ngrams(ac, 4)
        target_addr_5grams |= get_ngrams(ac, 5)

    print(f"  Target name_compact keys: {len(target_name_compact):,}", flush=True)
    print(f"  Target name_norm keys:    {len(target_name_norm):,}", flush=True)
    print(f"  Target name_tokens keys:  {len(target_name_tokens):,}", flush=True)
    print(f"  Target addr_compact keys: {len(target_addr_compact):,}", flush=True)
    print(f"  Target pref5 keys:        {len(target_pref5):,}", flush=True)
    print(f"  Target name words:        {len(target_words):,}", flush=True)
    print(f"  Target addr words:        {len(target_addr_words):,}", flush=True)
    print(f"  Target char 4-grams:      {len(target_char_4grams):,}", flush=True)
    print(f"  Target addr 5-grams:      {len(target_addr_5grams):,}", flush=True)

    # ── 4. Build Multi-Channel Indices from Pool ─────────────────────────
    print("\nScanning Pool (S2+S3) and building targeted multi-channel indices ...", flush=True)
    t0 = time.time()

    idx_name_compact = defaultdict(list)
    idx_name_norm = defaultdict(list)
    idx_name_tokens = defaultdict(list)
    idx_addr_compact = defaultdict(list)
    idx_addr_norm = defaultdict(list)
    idx_pref4 = defaultdict(list)
    idx_pref5 = defaultdict(list)
    idx_pref6 = defaultdict(list)
    idx_joint_num = defaultdict(list)
    idx_postal_name = defaultdict(list)
    idx_num_postal = defaultdict(list)
    idx_name_words = defaultdict(list)
    idx_addr_words = defaultdict(list)
    idx_name_4grams = defaultdict(list)
    idx_addr_5grams = defaultdict(list)

    pool_word_freq = Counter()
    pool_addr_word_freq = Counter()
    pool_ngram_freq = Counter()

    pool_countries = {}  # eid -> country_norm

    for source_file in ["train_source2_normalized.parquet", "train_source3_normalized.parquet"]:
        path = os.path.join(ARTIFACT_NORMALIZED, source_file)
        print(f"  Processing {source_file} ...", flush=True)
        chunk = pd.read_parquet(path, columns=cols)
        
        c_eids = chunk["entity_id"].values
        c_nc = chunk["name_compact"].values
        c_nn = chunk["name_norm"].values
        c_nt = chunk["name_tokens"].values
        c_ac = chunk["address_compact"].values
        c_an = chunk["address_norm"].values
        c_at = chunk["address_tokens"].values
        c_num = chunk["address_numbers"].values
        c_pc = chunk["postal_code"].values
        c_ctry = chunk["country_norm"].values

        for i in range(len(chunk)):
            eid = c_eids[i]
            nc = c_nc[i]
            nn = c_nn[i]
            nt = c_nt[i]
            ac = c_ac[i]
            an = c_an[i]
            at = c_at[i]
            num = c_num[i]
            pc = c_pc[i]
            ctry = c_ctry[i]

            if ctry:
                pool_countries[eid] = ctry

            # Channel 1: Exact Name
            if nc and nc in target_name_compact:
                idx_name_compact[nc].append(eid)
            if nn and nn in target_name_norm:
                idx_name_norm[nn].append(eid)

            # Channel 2: Exact Address
            if ac and ac in target_addr_compact:
                idx_addr_compact[ac].append(eid)
            if an and an in target_addr_norm:
                idx_addr_norm[an].append(eid)

            # Channel 5: Token Retrieval (Name + Address)
            if nt:
                if nt in target_name_tokens:
                    idx_name_tokens[nt].append(eid)
                words = nt.split()
                for w in words:
                    if w in target_words:
                        pool_word_freq[w] += 1
                        idx_name_words[w].append(eid)

                # Channel 7: Joint Keys
                if num and words:
                    jk = f"{num}_{words[0]}"
                    if jk in target_joint_num:
                        idx_joint_num[jk].append(eid)

            if at:
                for w in at.split():
                    if w in target_addr_words:
                        pool_addr_word_freq[w] += 1
                        idx_addr_words[w].append(eid)

            # Channel 6: Prefix Retrieval
            if nc:
                l_nc = len(nc)
                if l_nc >= 4 and nc[:4] in target_pref4:
                    idx_pref4[nc[:4]].append(eid)
                if l_nc >= 5 and nc[:5] in target_pref5:
                    idx_pref5[nc[:5]].append(eid)
                if l_nc >= 6 and nc[:6] in target_pref6:
                    idx_pref6[nc[:6]].append(eid)

            # Postal Keys
            if pc and len(pc) >= 3:
                if nc and len(nc) >= 3:
                    pk = f"{pc}_{nc[:3]}"
                    if pk in target_postal_name:
                        idx_postal_name[pk].append(eid)
                if num:
                    npk = f"{num}_{pc}"
                    if npk in target_num_postal:
                        idx_num_postal[npk].append(eid)

            # Channel 3: Character 4-Grams for Name
            if nc and len(nc) >= 4:
                ngs = get_ngrams(nc, 4) & target_char_4grams
                for ng in ngs:
                    pool_ngram_freq[ng] += 1
                    idx_name_4grams[ng].append(eid)

            # Channel 4: Character 5-Grams for Address
            if ac and len(ac) >= 5:
                angs = get_ngrams(ac, 5) & target_addr_5grams
                for ang in angs:
                    idx_addr_5grams[ang].append(eid)

        del chunk

    print(f"  Targeted indices built in {time.time()-t0:.1f}s!", flush=True)

    # Filter out ultra-frequent stop words / n-grams with large postings
    COMMON_NAME_WORDS = {w for w, count in pool_word_freq.items() if count > 2500 or len(w) < 3}
    COMMON_ADDR_WORDS = {w for w, count in pool_addr_word_freq.items() if count > 2500}
    COMMON_NGRAMS = {ng for ng, count in pool_ngram_freq.items() if count > 1000}

    print(f"  Active name words: {len(idx_name_words) - len(COMMON_NAME_WORDS):,}", flush=True)
    print(f"  Active addr words: {len(idx_addr_words) - len(COMMON_ADDR_WORDS):,}", flush=True)
    print(f"  Active char 4-grams: {len(idx_name_4grams) - len(COMMON_NGRAMS):,}", flush=True)

    # ── 5. Run Staged Scoring and Channel Evaluation ─────────────────────
    print("\n" + "=" * 70, flush=True)
    print("  RUNNING MULTI-CHANNEL SCORING ACROSS S1 ENTITIES", flush=True)
    print("=" * 70, flush=True)

    s1_ids = s1_val["entity_id"].values
    s1_nc = s1_val["name_compact"].values
    s1_nn = s1_val["name_norm"].values
    s1_nt = s1_val["name_tokens"].values
    s1_ac = s1_val["address_compact"].values
    s1_an = s1_val["address_norm"].values
    s1_at = s1_val["address_tokens"].values
    s1_num = s1_val["address_numbers"].values
    s1_pc = s1_val["postal_code"].values
    s1_ctry = s1_val["country_norm"].values

    channel_hits = defaultdict(int)
    all_entity_scores = {}

    t_score0 = time.time()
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

        # 1. EXACT NAME
        if nc and nc in idx_name_compact:
            for cid in idx_name_compact[nc]:
                cand_scores[cid] += 14.0
                channel_hits["exact_name_compact"] += 1
        if nn and nn in idx_name_norm:
            for cid in idx_name_norm[nn]:
                cand_scores[cid] += 12.0
                channel_hits["exact_name_norm"] += 1

        # 2. EXACT ADDRESS
        if ac and ac in idx_addr_compact:
            for cid in idx_addr_compact[ac]:
                cand_scores[cid] += 12.0
                channel_hits["exact_addr_compact"] += 1
        if an and an in idx_addr_norm:
            for cid in idx_addr_norm[an]:
                cand_scores[cid] += 10.0
                channel_hits["exact_addr_norm"] += 1

        # 3. EXACT TOKENS & RARE WORDS
        if nt:
            if nt in idx_name_tokens:
                for cid in idx_name_tokens[nt]:
                    cand_scores[cid] += 11.0
                    channel_hits["exact_name_tokens"] += 1
            words = nt.split()
            for w in words:
                if w in idx_name_words and w not in COMMON_NAME_WORDS:
                    postings = idx_name_words[w]
                    if len(postings) <= 300:
                        w_score = max(1.5, min(10.0, 500.0 / (pool_word_freq[w] + 1)))
                        for cid in postings:
                            cand_scores[cid] += w_score
                            channel_hits["rare_name_words"] += 1

        # 4. ADDRESS TOKENS (Distinctive Street Names)
        if at:
            for w in at.split():
                if w in idx_addr_words and w not in COMMON_ADDR_WORDS:
                    postings = idx_addr_words[w]
                    if len(postings) <= 250:
                        w_score = max(1.2, min(8.0, 350.0 / (pool_addr_word_freq[w] + 1)))
                        for cid in postings:
                            cand_scores[cid] += w_score
                            channel_hits["rare_addr_words"] += 1

        # 5. JOINT KEYS
        if num and nt:
            words = nt.split()
            if words:
                jk = f"{num}_{words[0]}"
                if jk in idx_joint_num:
                    for cid in idx_joint_num[jk]:
                        cand_scores[cid] += 8.0
                        channel_hits["joint_num_first_word"] += 1

        if pc and len(pc) >= 3:
            if nc and len(nc) >= 3:
                pk = f"{pc}_{nc[:3]}"
                if pk in idx_postal_name:
                    for cid in idx_postal_name[pk]:
                        cand_scores[cid] += 9.0
                        channel_hits["postal_name_prefix"] += 1
            if num:
                npk = f"{num}_{pc}"
                if npk in idx_num_postal:
                    for cid in idx_num_postal[npk]:
                        cand_scores[cid] += 9.0
                        channel_hits["num_postal"] += 1

        # 6. PREFIX RETRIEVAL
        if nc:
            if len(nc) >= 6:
                p6 = nc[:6]
                if p6 in idx_pref6:
                    postings = idx_pref6[p6]
                    if len(postings) <= 200:
                        for cid in postings:
                            cand_scores[cid] += 6.0
                            channel_hits["name_pref6"] += 1
            elif len(nc) >= 5:
                p5 = nc[:5]
                if p5 in idx_pref5:
                    postings = idx_pref5[p5]
                    if len(postings) <= 150:
                        for cid in postings:
                            cand_scores[cid] += 5.0
                            channel_hits["name_pref5"] += 1

        # 7. CHARACTER 4-GRAM NAME RETRIEVAL (Typo & Domain suffix recovery)
        if nc and len(nc) >= 4:
            s1_4g = [ng for ng in get_ngrams(nc, 4) if ng in idx_name_4grams and ng not in COMMON_NGRAMS]
            # Accumulate candidate overlap
            for ng in s1_4g:
                postings = idx_name_4grams[ng]
                if len(postings) <= 150:
                    ng_w = max(0.8, min(4.0, 60.0 / (pool_ngram_freq[ng] + 1)))
                    for cid in postings:
                        cand_scores[cid] += ng_w
                        channel_hits["char_4gram_name"] += 1

        # 8. CHARACTER 5-GRAM ADDRESS RETRIEVAL (Address variations)
        if ac and len(ac) >= 5:
            s1_a5g = [ang for ang in get_ngrams(ac, 5) if ang in idx_addr_5grams]
            for ang in s1_a5g:
                postings = idx_addr_5grams[ang]
                if len(postings) <= 100:
                    for cid in postings:
                        cand_scores[cid] += 1.0
                        channel_hits["char_5gram_addr"] += 1

        # 9. COUNTRY-AWARE SUPPORTING SIGNAL
        if ctry and cand_scores:
            for cid in list(cand_scores.keys()):
                cand_ctry = pool_countries.get(cid, "")
                if cand_ctry:
                    if cand_ctry == ctry:
                        cand_scores[cid] += 1.5
                    else:
                        cand_scores[cid] -= 2.0

        # Remove self
        cand_scores.pop(s1_id, None)
        all_entity_scores[s1_id] = cand_scores

    score_time = time.time() - t_score0
    print(f"Scoring completed in {score_time:.2f}s ({n_s1/score_time:.0f} entities/s)", flush=True)

    # ── 6. Evaluate Across K Values ───────────────────────────────────────
    print("\n" + "=" * 70, flush=True)
    print("  EVALUATING CANDIDATE RECALL ACROSS K VALUES", flush=True)
    print("=" * 70, flush=True)

    experiment_results = {}
    k_values = [25, 50, 75, 100, 150, 200]

    for k in k_values:
        cands_dict = {}
        for s1_id, scores in all_entity_scores.items():
            if scores:
                if len(scores) > k:
                    top = sorted(scores.items(), key=lambda x: -x[1])[:k]
                    cands_dict[s1_id] = {c for c, _ in top}
                else:
                    cands_dict[s1_id] = set(scores.keys())
            else:
                cands_dict[s1_id] = set()

        metrics = measure_candidate_recall(cands_dict, val_gt)
        metrics["k"] = k
        metrics["total_missed"] = metrics["total_true_matches"] - metrics["total_found"]
        metrics["runtime_seconds"] = round(score_time, 2)
        metrics["target_85_met"] = bool(metrics["candidate_recall"] >= 0.85)
        metrics["target_90_met"] = bool(metrics["candidate_recall"] >= 0.90)
        metrics["target_95_met"] = bool(metrics["candidate_recall"] >= 0.95)

        experiment_results[f"MultiChannel_K{k}"] = metrics

        print(f"K = {k:3d} | Recall: {metrics['candidate_recall']*100:6.2f}% | Precision: {metrics['candidate_precision']*100:5.2f}% | "
              f"Found: {metrics['total_found']:5d}/{metrics['total_true_matches']} (Missed: {metrics['total_missed']:4d}) | "
              f"Avg Cands: {metrics['avg_candidates_per_entity']:5.1f} | Perfect Recall: {metrics['perfect_recall_pct']:5.1f}%", flush=True)

    # ── 7. Error Analysis of Missed Matches at K=100 ─────────────────────
    print("\n" + "=" * 70, flush=True)
    print("  ERROR ANALYSIS ON MISSED MATCHES (at K=100)", flush=True)
    print("=" * 70, flush=True)

    k100_cands = {}
    for s1_id, scores in all_entity_scores.items():
        if scores:
            if len(scores) > 100:
                top = sorted(scores.items(), key=lambda x: -x[1])[:100]
                k100_cands[s1_id] = {c for c, _ in top}
            else:
                k100_cands[s1_id] = set(scores.keys())
        else:
            k100_cands[s1_id] = set()

    missed_pairs = []
    for s1_id, true_cands in val_gt.items():
        if not true_cands:
            continue
        cands = k100_cands.get(s1_id, set())
        for cid in true_cands:
            if cid not in cands:
                missed_pairs.append((s1_id, cid))

    print(f"Total missed pairs at K=100: {len(missed_pairs):,} / {total_true:,} ({len(missed_pairs)/total_true*100:.2f}%)", flush=True)

    # Categorize missed true matches
    # Quick lookup for S1 names & addresses
    s1_dict = s1_val.set_index("entity_id").to_dict(orient="index")

    # Sample categories
    cat_counts = Counter()
    for s1_id, cid in missed_pairs:
        s1_row = s1_dict.get(s1_id, {})
        s1_name = s1_row.get("name_norm", "")
        s1_addr = s1_row.get("address_norm", "")
        s1_num = s1_row.get("address_numbers", "")
        s1_pc = s1_row.get("postal_code", "")

        # Categorize
        if not s1_addr:
            cat_counts["missing_address"] += 1
        elif cid not in pool_countries:
            cat_counts["pool_missing_or_disjoint"] += 1
        elif len(s1_name) <= 4:
            cat_counts["short_name_or_acronym"] += 1
        else:
            cat_counts["complex_variation_or_low_overlap"] += 1

    print("Missed matches category breakdown:")
    for cat, count in cat_counts.most_common():
        pct = 100.0 * count / len(missed_pairs) if missed_pairs else 0.0
        print(f"  {cat:35s}: {count:5d} ({pct:5.1f}%)", flush=True)

    # ── 8. Save Artifacts ────────────────────────────────────────────────
    with open("artifacts/retrieval/retrieval_experiments.json", "w") as f:
        json.dump(experiment_results, f, indent=2)

    best_k = 100 if experiment_results["MultiChannel_K100"]["candidate_recall"] >= 0.85 else 150
    best_cfg = {
        "best_k": best_k,
        "metrics": experiment_results[f"MultiChannel_K{best_k}"],
        "active_channels": [
            "exact_name_compact (weight: 14.0)",
            "exact_name_norm (weight: 12.0)",
            "exact_addr_compact (weight: 12.0)",
            "exact_addr_norm (weight: 10.0)",
            "exact_name_tokens (weight: 11.0)",
            "rare_name_words (weight: 1.5 - 10.0)",
            "rare_addr_words (weight: 1.2 - 8.0)",
            "joint_num_first_word (weight: 8.0)",
            "postal_name_prefix (weight: 9.0)",
            "num_postal (weight: 9.0)",
            "name_pref6 (weight: 6.0)",
            "name_pref5 (weight: 5.0)",
            "char_4gram_name (weight: 0.8 - 4.0)",
            "char_5gram_addr (weight: 1.0)",
            "country_norm_support (boost: +1.5 / -2.0)"
        ],
        "channel_hit_counts": dict(channel_hits),
        "total_runtime_seconds": round(time.time() - t_start, 2)
    }
    with open("artifacts/retrieval/best_retrieval_config.json", "w") as f:
        json.dump(best_cfg, f, indent=2)

    missed_analysis = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_true_matches": total_true,
        "evaluated_k": 100,
        "total_found": experiment_results["MultiChannel_K100"]["total_found"],
        "total_missed": experiment_results["MultiChannel_K100"]["total_missed"],
        "candidate_recall": experiment_results["MultiChannel_K100"]["candidate_recall"],
        "category_breakdown": dict(cat_counts),
        "category_percentages": {k: round(100.0 * v / len(missed_pairs), 2) for k, v in cat_counts.items()} if missed_pairs else {}
    }
    with open("artifacts/retrieval/missed_candidate_analysis.json", "w") as f:
        json.dump(missed_analysis, f, indent=2)

    print(f"\nArtifacts saved successfully in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    run_experiments()
