"""
src/soft_tfidf.py — Soft-TF-IDF and rarity-weighted similarity signals.

Standard TF-IDF cosine treats every vocabulary entry as a hard match.
Soft-TF-IDF gives partial credit when two *different* tokens are
lexically close (e.g. "tech" vs "technologies"), weighted by their IDF
so that rare, discriminative tokens count more than common ones.

Run:  python -m src.soft_tfidf  (demo on a few pairs)
"""

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from rapidfuzz import fuzz


# ──────────────────────────────────────────────────────────────────────
# IDF computation
# ──────────────────────────────────────────────────────────────────────

class IDFStore:
    """
    Compute and cache IDF weights from a corpus of tokenised strings.
    
    idf(t) = log( N / (1 + df(t)) )  where df(t) = number of documents
    containing token t, and N = total documents.
    """

    def __init__(self):
        self.idf: Dict[str, float] = {}
        self.n_docs: int = 0
        self.default_idf: float = 0.0

    def fit(self, tokenised_docs: List[str]) -> "IDFStore":
        """
        Fit IDF from a list of space-separated token strings.
        """
        df = Counter()
        n = 0
        for doc in tokenised_docs:
            if not doc:
                n += 1
                continue
            tokens = set(doc.split())
            for t in tokens:
                df[t] += 1
            n += 1
        self.n_docs = n
        self.idf = {t: math.log(n / (1 + c)) for t, c in df.items()}
        self.default_idf = math.log(n)  # unseen token gets max IDF
        return self

    def get(self, token: str) -> float:
        return self.idf.get(token, self.default_idf)

    def get_tokens_idf(self, tokens: List[str]) -> List[Tuple[str, float]]:
        """Return [(token, idf), ...] sorted by descending IDF (rarest first)."""
        pairs = [(t, self.get(t)) for t in tokens]
        pairs.sort(key=lambda x: -x[1])
        return pairs


# ──────────────────────────────────────────────────────────────────────
# Soft-TF-IDF similarity
# ──────────────────────────────────────────────────────────────────────

def soft_tfidf_similarity(
    tokens_a: List[str],
    tokens_b: List[str],
    idf_store: IDFStore,
    char_sim_threshold: float = 0.8,
) -> float:
    """
    Compute the Soft-TF-IDF similarity between two token lists.
    
    For each token in A, find the closest token in B (by Jaro-Winkler).
    If the best match exceeds `char_sim_threshold`, use its similarity
    weighted by the token's IDF.  The result is normalised by the total
    IDF mass of A.
    
    Returns a value in [0, 1].
    """
    if not tokens_a or not tokens_b:
        return 0.0

    total_weight = 0.0
    matched_weight = 0.0

    for ta in tokens_a:
        idf_a = idf_store.get(ta)
        total_weight += idf_a

        best_sim = 0.0
        for tb in tokens_b:
            # Jaro-Winkler via rapidfuzz (returns 0-100)
            sim = fuzz.ratio(ta, tb) / 100.0
            if sim > best_sim:
                best_sim = sim

        if best_sim >= char_sim_threshold:
            matched_weight += idf_a * best_sim

    if total_weight == 0:
        return 0.0
    return matched_weight / total_weight


def idf_weighted_token_overlap(
    tokens_a: List[str],
    tokens_b: List[str],
    idf_store: IDFStore,
) -> float:
    """
    IDF-weighted Jaccard-style overlap.
    
    sum(idf(t) for t in A ∩ B) / sum(idf(t) for t in A ∪ B)
    """
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 0.0

    intersection = set_a & set_b
    union = set_a | set_b

    num = sum(idf_store.get(t) for t in intersection)
    den = sum(idf_store.get(t) for t in union)
    if den == 0:
        return 0.0
    return num / den


def rare_token_overlap(
    tokens_a: List[str],
    tokens_b: List[str],
    idf_store: IDFStore,
    top_n: int = 3,
) -> float:
    """
    Fraction of the top-N rarest tokens in A that also appear in B.
    
    Rare tokens are more discriminative — if two records share an
    unusual business name token, they're more likely to match.
    """
    if not tokens_a or not tokens_b:
        return 0.0

    set_b = set(tokens_b)
    ranked = idf_store.get_tokens_idf(tokens_a)
    top = ranked[:top_n]
    if not top:
        return 0.0

    matches = sum(1 for t, _ in top if t in set_b)
    return matches / len(top)


def token_jaccard(tokens_a: List[str], tokens_b: List[str]) -> float:
    """Plain Jaccard similarity between two token sets."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def common_token_count(tokens_a: List[str], tokens_b: List[str]) -> int:
    """Number of tokens in common."""
    return len(set(tokens_a) & set(tokens_b))


# ──────────────────────────────────────────────────────────────────────
# CLI demo
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quick sanity check with toy examples
    corpus = [
        "acme corporation",
        "acme corp",
        "global tech solutions",
        "global technology solutions",
        "raj enterprises private limited",
        "raj enterpr pvt ltd",
        "starbucks coffee",
        "starbucks",
    ]
    idf = IDFStore().fit(corpus)

    pairs = [
        ("acme corporation".split(), "acme corp".split()),
        ("global tech solutions".split(), "global technology solutions".split()),
        ("raj enterprises private limited".split(), "raj enterpr pvt ltd".split()),
        ("starbucks coffee".split(), "starbucks".split()),
    ]

    for a, b in pairs:
        s = soft_tfidf_similarity(a, b, idf)
        j = token_jaccard(a, b)
        iw = idf_weighted_token_overlap(a, b, idf)
        ro = rare_token_overlap(a, b, idf)
        print(f"  {' '.join(a):40s}  vs  {' '.join(b):40s}")
        print(f"    soft-tfidf={s:.3f}  jaccard={j:.3f}  idf-overlap={iw:.3f}  rare-overlap={ro:.3f}")
