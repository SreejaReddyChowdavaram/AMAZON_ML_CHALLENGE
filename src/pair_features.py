"""
src/pair_features.py — Pairwise feature engineering for candidate pairs.

For each (S1, candidate) pair, compute a compact, interpretable feature
vector covering name, address, country, and cross-field signals.

Run:  python -m src.pair_features  (builds features for train candidates)
"""

import os
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from src.soft_tfidf import (
    IDFStore,
    soft_tfidf_similarity,
    idf_weighted_token_overlap,
    rare_token_overlap,
    token_jaccard,
    common_token_count,
)
from src.config import (
    ARTIFACT_NORMALIZED, ARTIFACT_CANDIDATES, ARTIFACT_PREDICTIONS,
    ensure_dirs,
)


# ──────────────────────────────────────────────────────────────────────
# Individual feature functions
# ──────────────────────────────────────────────────────────────────────

def _safe_ratio(a: str, b: str) -> float:
    """Normalised edit similarity via rapidfuzz (0-1)."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return fuzz.ratio(a, b) / 100.0


def _token_sort_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return fuzz.token_sort_ratio(a, b) / 100.0


def _partial_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return fuzz.partial_ratio(a, b) / 100.0


def _length_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    return min(la, lb) / max(la, lb)


def _number_agreement(nums_a: str, nums_b: str) -> float:
    """Jaccard overlap of numeric sequences in addresses."""
    set_a = set(nums_a.split()) if nums_a else set()
    set_b = set(nums_b.split()) if nums_b else set()
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _postal_agreement(pc_a: str, pc_b: str) -> float:
    """1 if postal codes match, 0 if both present and differ, 0.5 if missing."""
    if not pc_a and not pc_b:
        return 0.5  # both missing — uninformative
    if not pc_a or not pc_b:
        return 0.5  # one missing
    return 1.0 if pc_a == pc_b else 0.0


def _country_exact(c_a: str, c_b: str) -> float:
    """1 if countries match, 0 if both present and differ, 0.5 if missing."""
    if not c_a and not c_b:
        return 0.5
    if not c_a or not c_b:
        return 0.5
    return 1.0 if c_a == c_b else 0.0


# ──────────────────────────────────────────────────────────────────────
# Feature vector computation
# ──────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    # Name features (8)
    "name_exact",
    "name_tfidf_sim",         # placeholder — filled by caller with cosine
    "name_char_sim",
    "name_token_sort_sim",
    "name_token_jaccard",
    "name_edit_sim",
    "name_common_tokens",
    "name_rare_overlap",
    "name_length_ratio",
    # Address features (10)
    "addr_exact",
    "addr_tfidf_sim",         # placeholder
    "addr_char_sim",
    "addr_token_sort_sim",
    "addr_token_jaccard",
    "addr_edit_sim",
    "addr_number_agreement",
    "addr_postal_agreement",
    "addr_common_tokens",
    "addr_rare_overlap",
    "addr_length_ratio",
    # Country features (2)
    "country_exact",
    "country_missing",
    # Cross-field (4)
    "strong_name_strong_addr",
    "strong_name_weak_addr",
    "weak_name_strong_addr",
    "both_weak",
]

N_FEATURES = len(FEATURE_NAMES)


def compute_pair_features(
    s1_row: dict,
    cand_row: dict,
    name_idf: IDFStore,
    addr_idf: IDFStore,
    name_tfidf_sim: float = 0.0,
    addr_tfidf_sim: float = 0.0,
) -> np.ndarray:
    """
    Compute the full feature vector for a single (S1, candidate) pair.
    
    s1_row / cand_row must have the normalized columns:
      name_norm, name_compact, name_tokens,
      address_norm, address_compact, address_tokens,
      address_numbers, postal_code, country_norm
    
    name_tfidf_sim / addr_tfidf_sim are pre-computed cosine similarities
    from the TF-IDF retrieval stage (passed in to avoid re-computing).
    """
    feats = np.zeros(N_FEATURES, dtype=np.float32)

    # --- Name features ---
    nn1, nn2 = s1_row.get("name_norm", ""), cand_row.get("name_norm", "")
    nc1, nc2 = s1_row.get("name_compact", ""), cand_row.get("name_compact", "")
    nt1 = s1_row.get("name_tokens", "").split() if s1_row.get("name_tokens") else []
    nt2 = cand_row.get("name_tokens", "").split() if cand_row.get("name_tokens") else []

    feats[0] = 1.0 if nc1 and nc2 and nc1 == nc2 else 0.0  # name_exact
    feats[1] = name_tfidf_sim                                 # name_tfidf_sim
    feats[2] = _safe_ratio(nn1, nn2)                          # name_char_sim
    feats[3] = _token_sort_ratio(nn1, nn2)                    # name_token_sort_sim
    feats[4] = token_jaccard(nt1, nt2)                        # name_token_jaccard
    feats[5] = _safe_ratio(nc1, nc2)                          # name_edit_sim
    feats[6] = common_token_count(nt1, nt2)                   # name_common_tokens
    feats[7] = rare_token_overlap(nt1, nt2, name_idf)         # name_rare_overlap
    feats[8] = _length_ratio(nn1, nn2)                        # name_length_ratio

    # --- Address features ---
    an1, an2 = s1_row.get("address_norm", ""), cand_row.get("address_norm", "")
    ac1, ac2 = s1_row.get("address_compact", ""), cand_row.get("address_compact", "")
    at1 = s1_row.get("address_tokens", "").split() if s1_row.get("address_tokens") else []
    at2 = cand_row.get("address_tokens", "").split() if cand_row.get("address_tokens") else []
    nums1 = s1_row.get("address_numbers", "")
    nums2 = cand_row.get("address_numbers", "")
    pc1 = s1_row.get("postal_code", "")
    pc2 = cand_row.get("postal_code", "")

    feats[9] = 1.0 if ac1 and ac2 and ac1 == ac2 else 0.0    # addr_exact
    feats[10] = addr_tfidf_sim                                  # addr_tfidf_sim
    feats[11] = _safe_ratio(an1, an2)                           # addr_char_sim
    feats[12] = _token_sort_ratio(an1, an2)                     # addr_token_sort_sim
    feats[13] = token_jaccard(at1, at2)                         # addr_token_jaccard
    feats[14] = _safe_ratio(ac1, ac2)                           # addr_edit_sim
    feats[15] = _number_agreement(nums1, nums2)                 # addr_number_agreement
    feats[16] = _postal_agreement(pc1, pc2)                     # addr_postal_agreement
    feats[17] = common_token_count(at1, at2)                    # addr_common_tokens
    feats[18] = rare_token_overlap(at1, at2, addr_idf)          # addr_rare_overlap
    feats[19] = _length_ratio(an1, an2)                         # addr_length_ratio

    # --- Country features ---
    cn1 = s1_row.get("country_norm", "")
    cn2 = cand_row.get("country_norm", "")
    feats[20] = _country_exact(cn1, cn2)                        # country_exact
    feats[21] = 1.0 if (not cn1 or not cn2) else 0.0           # country_missing

    # --- Cross-field signals ---
    strong_name = feats[2] >= 0.85  # char sim
    strong_addr = feats[11] >= 0.85
    weak_name = feats[2] < 0.5
    weak_addr = feats[11] < 0.5

    feats[22] = 1.0 if strong_name and strong_addr else 0.0    # both strong
    feats[23] = 1.0 if strong_name and not strong_addr else 0.0
    feats[24] = 1.0 if not strong_name and strong_addr else 0.0
    feats[25] = 1.0 if weak_name and weak_addr else 0.0        # both weak

    return feats


def build_pair_features_batch(
    s1_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    candidates: Dict[str, List[str]],
    name_idf: IDFStore,
    addr_idf: IDFStore,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Compute feature vectors for all candidate pairs in batch.
    
    Returns:
      pairs_df: DataFrame with [s1_id, cand_id, label (if available)]
      features: np.ndarray of shape (n_pairs, N_FEATURES)
    """
    # Filter s1_df and pool_df to only needed entity IDs for massive speedup
    needed_s1 = set(candidates.keys())
    needed_pool = {cid for cids in candidates.values() for cid in cids if cid}

    s1_sub = s1_df[s1_df["entity_id"].isin(needed_s1)]
    pool_sub = pool_df[pool_df["entity_id"].isin(needed_pool)]

    pool_index = pool_sub.set_index("entity_id").to_dict("index")
    s1_index = s1_sub.set_index("entity_id").to_dict("index")

    pair_rows = []
    feat_list = []

    for s1_id, cand_ids in candidates.items():
        if s1_id not in s1_index:
            continue
        s1_row = s1_index[s1_id]
        for cid in cand_ids:
            if cid not in pool_index:
                continue
            cand_row = pool_index[cid]
            feats = compute_pair_features(s1_row, cand_row, name_idf, addr_idf)
            pair_rows.append({"s1_id": s1_id, "cand_id": cid})
            feat_list.append(feats)

    pairs_df = pd.DataFrame(pair_rows)
    features = np.array(feat_list, dtype=np.float32) if feat_list else np.empty((0, N_FEATURES), dtype=np.float32)

    return pairs_df, features


def build_pair_features_chunk_optimized(
    s1_chunk_df: pd.DataFrame,
    chunk_candidates: Dict[str, List[str]],
    pool_cols: Dict[str, np.ndarray],
    id_to_idx: Dict[str, int],
    name_idf: IDFStore,
    addr_idf: IDFStore,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Optimized pairwise feature extraction.

    IMPORTANT:
    - Keeps the same 26 features.
    - Keeps the same feature order.
    - Keeps float32 output.
    - Keeps the same feature semantics.
    - Optimized for large-scale test inference.
    """

    # ---------------------------------------------------------
    # LOCAL REFERENCES
    # ---------------------------------------------------------
    # Local variable references are faster inside the hot loop.
    fuzz_ratio = fuzz.ratio
    fuzz_token_sort = fuzz.token_sort_ratio

    # ---------------------------------------------------------
    # 1. PRECOMPUTE S1-SIDE INFORMATION
    # ---------------------------------------------------------
    s1_pre = []

    for row in s1_chunk_df.itertuples(index=False):

        # Convert named tuple access to normal attributes.
        # getattr keeps this compatible with the existing dataframe.
        eid = row.entity_id

        nn1 = getattr(row, "name_norm", "") or ""
        nc1 = getattr(row, "name_compact", "") or ""
        nt1_str = getattr(row, "name_tokens", "") or ""

        an1 = getattr(row, "address_norm", "") or ""
        ac1 = getattr(row, "address_compact", "") or ""
        at1_str = getattr(row, "address_tokens", "") or ""

        nums1_str = getattr(row, "address_numbers", "") or ""
        pc1 = getattr(row, "postal_code", "") or ""
        cn1 = getattr(row, "country_norm", "") or ""

        # Token sets
        nt1_set = set(nt1_str.split()) if nt1_str else set()
        at1_set = set(at1_str.split()) if at1_str else set()

        # Number set
        nums1_set = set(nums1_str.split()) if nums1_str else set()

        # Rare tokens — calculated once per S1 entity.
        if nt1_set:
            nt1_list = list(nt1_set)
            top_name_rare = [
                t for t, _ in name_idf.get_tokens_idf(nt1_list)[:3]
            ]
        else:
            top_name_rare = []

        if at1_set:
            at1_list = list(at1_set)
            top_addr_rare = [
                t for t, _ in addr_idf.get_tokens_idf(at1_list)[:3]
            ]
        else:
            top_addr_rare = []

        s1_pre.append(
            (
                eid,
                nn1,
                nc1,
                nt1_set,
                len(nt1_set),
                an1,
                ac1,
                at1_set,
                len(at1_set),
                nums1_set,
                pc1,
                cn1,
                top_name_rare,
                len(top_name_rare),
                top_addr_rare,
                len(top_addr_rare),
                len(nn1),
                len(nc1),
                len(an1),
                len(ac1),
            )
        )

    # ---------------------------------------------------------
    # 2. BUILD CANDIDATE MAP
    # ---------------------------------------------------------
    needed_candidate_indices = set()
    s1_candidate_map = []
    total_pairs = 0

    for s1 in s1_pre:

        eid = s1[0]

        candidate_ids = chunk_candidates.get(eid, [])

        valid = []

        for cid in candidate_ids:

            c_idx = id_to_idx.get(cid)

            if c_idx is not None:
                valid.append((cid, c_idx))
                needed_candidate_indices.add(c_idx)
                total_pairs += 1

        s1_candidate_map.append(valid)

    # No pairs
    if total_pairs == 0:
        return (
            pd.DataFrame(columns=["s1_id", "cand_id"]),
            np.empty((0, N_FEATURES), dtype=np.float32),
        )

    # ---------------------------------------------------------
    # 3. LOCALIZE POOL ARRAYS
    # ---------------------------------------------------------
    p_name_norm = pool_cols["name_norm"]
    p_name_compact = pool_cols["name_compact"]
    p_name_tokens = pool_cols["name_tokens"]

    p_addr_norm = pool_cols["address_norm"]
    p_addr_compact = pool_cols["address_compact"]
    p_addr_tokens = pool_cols["address_tokens"]

    p_addr_nums = pool_cols["address_numbers"]
    p_postal = pool_cols["postal_code"]
    p_country = pool_cols["country_norm"]

    # ---------------------------------------------------------
    # 4. PRECOMPUTE CANDIDATE INFORMATION
    # ---------------------------------------------------------
    #
    # Instead of repeatedly splitting strings inside the pair loop,
    # everything is prepared once per unique candidate.
    #
    cand_cache = {}

    for c_idx in needed_candidate_indices:

        nn2 = p_name_norm[c_idx] or ""
        nc2 = p_name_compact[c_idx] or ""
        nt2_str = p_name_tokens[c_idx] or ""

        an2 = p_addr_norm[c_idx] or ""
        ac2 = p_addr_compact[c_idx] or ""
        at2_str = p_addr_tokens[c_idx] or ""

        nums2_str = p_addr_nums[c_idx] or ""

        nt2_set = set(nt2_str.split()) if nt2_str else set()
        at2_set = set(at2_str.split()) if at2_str else set()
        nums2_set = set(nums2_str.split()) if nums2_str else set()

        cand_cache[c_idx] = (
            nn2,
            nc2,
            nt2_set,
            len(nt2_set),
            an2,
            ac2,
            at2_set,
            len(at2_set),
            nums2_set,
            p_postal[c_idx] or "",
            p_country[c_idx] or "",
            len(nn2),
            len(nc2),
            len(an2),
            len(ac2),
        )

    # ---------------------------------------------------------
    # 5. PREALLOCATE OUTPUT
    # ---------------------------------------------------------
    features = np.empty(
        (total_pairs, N_FEATURES),
        dtype=np.float32
    )

    # Lists are cheaper than millions of dictionaries.
    out_s1 = [None] * total_pairs
    out_cand = [None] * total_pairs

    # ---------------------------------------------------------
    # 6. HOT LOOP
    # ---------------------------------------------------------
    pair_idx = 0

    for s1_i, s1 in enumerate(s1_pre):

        (
            s1_id,
            nn1,
            nc1,
            nt1_set,
            nt1_len,
            an1,
            ac1,
            at1_set,
            at1_len,
            nums1_set,
            pc1,
            cn1,
            top_name_rare,
            top_name_rare_len,
            top_addr_rare,
            top_addr_rare_len,
            len_nn1,
            len_nc1,
            len_an1,
            len_ac1,
        ) = s1

        # Candidate list for this S1 entity
        valid_candidates = s1_candidate_map[s1_i]

        for cid, c_idx in valid_candidates:

            (
                nn2,
                nc2,
                nt2_set,
                nt2_len,
                an2,
                ac2,
                at2_set,
                at2_len,
                nums2_set,
                pc2,
                cn2,
                len_nn2,
                len_nc2,
                len_an2,
                len_ac2,
            ) = cand_cache[c_idx]

            # =================================================
            # NAME FEATURES
            # =================================================

            # f0: exact compact name
            f0 = (
                1.0
                if nc1 and nc2 and nc1 == nc2
                else 0.0
            )

            # f1: TF-IDF placeholder
            f1 = 0.0

            # f2: character similarity
            if not nn1 and not nn2:
                f2 = 1.0
            elif not nn1 or not nn2:
                f2 = 0.0
            elif nn1 == nn2:
                f2 = 1.0
            else:
                f2 = fuzz_ratio(nn1, nn2) / 100.0

            # f3: token-sort similarity
            if not nn1 and not nn2:
                f3 = 1.0
            elif not nn1 or not nn2:
                f3 = 0.0
            elif nn1 == nn2:
                f3 = 1.0
            else:
                f3 = fuzz_token_sort(nn1, nn2) / 100.0

            # f4: token Jaccard
            if nt1_set or nt2_set:
                intersection = len(nt1_set & nt2_set)
                union = nt1_len + nt2_len - intersection
                f4 = intersection / union if union else 0.0
            else:
                f4 = 0.0

            # f5: compact-name edit similarity
            if not nc1 and not nc2:
                f5 = 1.0
            elif not nc1 or not nc2:
                f5 = 0.0
            elif nc1 == nc2:
                f5 = 1.0
            else:
                f5 = fuzz_ratio(nc1, nc2) / 100.0

            # f6: common name tokens
            f6 = float(len(nt1_set & nt2_set))

            # f7: rare token overlap
            if top_name_rare_len and nt2_set:
                f7 = (
                    sum(t in nt2_set for t in top_name_rare)
                    / top_name_rare_len
                )
            else:
                f7 = 0.0

            # f8: name length ratio
            max_len = max(len_nn1, len_nn2)
            if max_len:
                f8 = min(len_nn1, len_nn2) / max_len
            else:
                f8 = 1.0

            # =================================================
            # ADDRESS FEATURES
            # =================================================

            # f9: exact compact address
            f9 = (
                1.0
                if ac1 and ac2 and ac1 == ac2
                else 0.0
            )

            # f10: TF-IDF placeholder
            f10 = 0.0

            # f11: address character similarity
            if not an1 and not an2:
                f11 = 1.0
            elif not an1 or not an2:
                f11 = 0.0
            elif an1 == an2:
                f11 = 1.0
            else:
                f11 = fuzz_ratio(an1, an2) / 100.0

            # f12: address token-sort similarity
            if not an1 and not an2:
                f12 = 1.0
            elif not an1 or not an2:
                f12 = 0.0
            elif an1 == an2:
                f12 = 1.0
            else:
                f12 = fuzz_token_sort(an1, an2) / 100.0

            # f13: address token Jaccard
            if at1_set or at2_set:
                intersection = len(at1_set & at2_set)
                union = at1_len + at2_len - intersection
                f13 = intersection / union if union else 0.0
            else:
                f13 = 0.0

            # f14: compact address edit similarity
            if not ac1 and not ac2:
                f14 = 1.0
            elif not ac1 or not ac2:
                f14 = 0.0
            elif ac1 == ac2:
                f14 = 1.0
            else:
                f14 = fuzz_ratio(ac1, ac2) / 100.0

            # f15: number agreement
            if not nums1_set and not nums2_set:
                f15 = 1.0
            elif not nums1_set or not nums2_set:
                f15 = 0.0
            else:
                intersection = len(nums1_set & nums2_set)
                union = (
                    len(nums1_set)
                    + len(nums2_set)
                    - intersection
                )
                f15 = intersection / union if union else 0.0

            # f16: postal agreement
            if not pc1 and not pc2:
                f16 = 0.5
            elif not pc1 or not pc2:
                f16 = 0.5
            else:
                f16 = 1.0 if pc1 == pc2 else 0.0

            # f17: common address tokens
            f17 = float(len(at1_set & at2_set))

            # f18: rare address overlap
            if top_addr_rare_len and at2_set:
                f18 = (
                    sum(t in at2_set for t in top_addr_rare)
                    / top_addr_rare_len
                )
            else:
                f18 = 0.0

            # f19: address length ratio
            max_len = max(len_an1, len_an2)
            if max_len:
                f19 = min(len_an1, len_an2) / max_len
            else:
                f19 = 1.0

            # =================================================
            # COUNTRY FEATURES
            # =================================================

            # f20
            if not cn1 and not cn2:
                f20 = 0.5
            elif not cn1 or not cn2:
                f20 = 0.5
            else:
                f20 = 1.0 if cn1 == cn2 else 0.0

            # f21
            f21 = 1.0 if (not cn1 or not cn2) else 0.0

            # =================================================
            # CROSS-FIELD FEATURES
            # =================================================

            strong_name = f2 >= 0.85
            strong_addr = f11 >= 0.85

            weak_name = f2 < 0.5
            weak_addr = f11 < 0.5

            # f22
            f22 = 1.0 if strong_name and strong_addr else 0.0

            # f23
            f23 = 1.0 if strong_name and not strong_addr else 0.0

            # f24
            f24 = 1.0 if not strong_name and strong_addr else 0.0

            # f25
            f25 = 1.0 if weak_name and weak_addr else 0.0

            # =================================================
            # WRITE FEATURES
            # =================================================

            features[pair_idx, 0] = f0
            features[pair_idx, 1] = f1
            features[pair_idx, 2] = f2
            features[pair_idx, 3] = f3
            features[pair_idx, 4] = f4
            features[pair_idx, 5] = f5
            features[pair_idx, 6] = f6
            features[pair_idx, 7] = f7
            features[pair_idx, 8] = f8

            features[pair_idx, 9] = f9
            features[pair_idx, 10] = f10
            features[pair_idx, 11] = f11
            features[pair_idx, 12] = f12
            features[pair_idx, 13] = f13
            features[pair_idx, 14] = f14
            features[pair_idx, 15] = f15
            features[pair_idx, 16] = f16
            features[pair_idx, 17] = f17
            features[pair_idx, 18] = f18
            features[pair_idx, 19] = f19

            features[pair_idx, 20] = f20
            features[pair_idx, 21] = f21
            features[pair_idx, 22] = f22
            features[pair_idx, 23] = f23
            features[pair_idx, 24] = f24
            features[pair_idx, 25] = f25

            # Store IDs without creating a dictionary.
            out_s1[pair_idx] = s1_id
            out_cand[pair_idx] = cid

            pair_idx += 1

    # ---------------------------------------------------------
    # 7. BUILD PAIRS DATAFRAME ONCE
    # ---------------------------------------------------------
    pairs_df = pd.DataFrame(
        {
            "s1_id": out_s1,
            "cand_id": out_cand,
        }
    )

    return pairs_df, features


if __name__ == "__main__":
    print("pair_features module — import and call build_pair_features_batch()")
    print(f"Feature count: {N_FEATURES}")
    print(f"Feature names: {FEATURE_NAMES}")
