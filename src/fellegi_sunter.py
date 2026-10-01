"""
src/fellegi_sunter.py — Probabilistic record linkage (Fellegi-Sunter model).

This is the PRIMARY matching model for the baseline track.
NO gradient boosting, NO neural networks.

The model estimates:
  m(f) = P(feature f | records match)
  u(f) = P(feature f | records do not match)

Then computes a log-likelihood ratio (linkage weight) per pair:
  w = Σ_f  log(m(f)/u(f))   if feature f agrees
  w = Σ_f  log((1-m(f))/(1-u(f)))  if feature f disagrees

High w → probable match, low w → probable non-match.

Training uses the known ground truth to estimate m/u distributions
with hard-negative sampling for realistic non-match examples.

Run:  python -m src.fellegi_sunter
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from joblib import dump, load

from src.pair_features import FEATURE_NAMES, N_FEATURES
from src.config import (
    ARTIFACT_MODELS, ARTIFACT_PREDICTIONS, ensure_dirs,
)


class FellegiSunterModel:
    """
    Fellegi-Sunter probabilistic record linkage model.
    
    For each feature, we discretise it into bins and estimate
    m-probability (agreement under match) and u-probability
    (agreement under non-match).  The linkage weight is the sum
    of log-likelihood ratios across features.
    """

    def __init__(self, n_bins: int = 10, smoothing: float = 1e-3):
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.bin_edges: List[np.ndarray] = []
        self.m_probs: List[np.ndarray] = []  # P(bin | match) per feature
        self.u_probs: List[np.ndarray] = []  # P(bin | non-match) per feature
        self.log_ratios: List[np.ndarray] = []  # log(m/u) per bin per feature
        self.feature_names = FEATURE_NAMES
        self.is_fitted = False

    def fit(
        self,
        X_match: np.ndarray,
        X_nonmatch: np.ndarray,
    ) -> "FellegiSunterModel":
        """
        Estimate m and u distributions from labelled examples.
        
        X_match:    feature matrix for known match pairs     (n_pos, n_features)
        X_nonmatch: feature matrix for known non-match pairs (n_neg, n_features)
        """
        assert X_match.shape[1] == N_FEATURES
        assert X_nonmatch.shape[1] == N_FEATURES

        self.bin_edges = []
        self.m_probs = []
        self.u_probs = []
        self.log_ratios = []

        all_data = np.vstack([X_match, X_nonmatch])

        for j in range(N_FEATURES):
            col = all_data[:, j]
            # Compute bin edges from combined data
            unique_vals = np.unique(col)
            if len(unique_vals) <= self.n_bins:
                # Feature has few unique values — use them as boundaries
                edges = np.concatenate([[-np.inf], (unique_vals[:-1] + unique_vals[1:]) / 2, [np.inf]])
            else:
                percentiles = np.linspace(0, 100, self.n_bins + 1)
                edges = np.percentile(col, percentiles)
                edges[0] = -np.inf
                edges[-1] = np.inf
                # Remove duplicate edges
                edges = np.unique(edges)
                if len(edges) < 3:
                    edges = np.array([-np.inf, np.median(col), np.inf])

            n_bins_actual = len(edges) - 1

            # Bin match and non-match values
            m_binned = np.digitize(X_match[:, j], edges) - 1
            u_binned = np.digitize(X_nonmatch[:, j], edges) - 1

            # Clip to valid range
            m_binned = np.clip(m_binned, 0, n_bins_actual - 1)
            u_binned = np.clip(u_binned, 0, n_bins_actual - 1)

            # Count + smooth
            m_counts = np.bincount(m_binned, minlength=n_bins_actual).astype(float) + self.smoothing
            u_counts = np.bincount(u_binned, minlength=n_bins_actual).astype(float) + self.smoothing

            # Normalise to probabilities
            m_prob = m_counts / m_counts.sum()
            u_prob = u_counts / u_counts.sum()

            # Log-likelihood ratio per bin
            log_ratio = np.log(m_prob / u_prob)

            self.bin_edges.append(edges)
            self.m_probs.append(m_prob)
            self.u_probs.append(u_prob)
            self.log_ratios.append(log_ratio)

        self.is_fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the Fellegi-Sunter linkage weight for each row in X.
        
        Returns array of shape (n_samples,) — higher = more likely a match.
        """
        assert self.is_fitted, "Model must be fitted first."
        assert X.shape[1] == N_FEATURES

        scores = np.zeros(X.shape[0], dtype=np.float64)

        for j in range(N_FEATURES):
            binned = np.digitize(X[:, j], self.bin_edges[j]) - 1
            binned = np.clip(binned, 0, len(self.log_ratios[j]) - 1)
            scores += self.log_ratios[j][binned]

        return scores

    def score_to_probability(self, scores: np.ndarray) -> np.ndarray:
        """
        Convert linkage weights to approximate match probabilities via sigmoid.
        
        P(match | w) ≈ sigmoid(w) = 1 / (1 + exp(-w))
        """
        return 1.0 / (1.0 + np.exp(-scores))

    def feature_importance(self) -> pd.DataFrame:
        """
        Return feature importance as the max absolute log-ratio per feature.
        
        Features with wide m/u separation are more discriminative.
        """
        rows = []
        for j, name in enumerate(self.feature_names):
            lr = self.log_ratios[j]
            rows.append({
                "feature": name,
                "max_log_ratio": float(np.max(lr)),
                "min_log_ratio": float(np.min(lr)),
                "range": float(np.max(lr) - np.min(lr)),
            })
        df = pd.DataFrame(rows).sort_values("range", ascending=False)
        return df

    def save(self, path: str):
        """Save model to disk."""
        dump(self, path)

    @classmethod
    def load(cls, path: str) -> "FellegiSunterModel":
        """Load model from disk."""
        return load(path)


# ──────────────────────────────────────────────────────────────────────
# Hard-negative sampling
# ──────────────────────────────────────────────────────────────────────

def sample_hard_negatives(
    s1_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    ground_truth: Dict[str, set],
    candidates: Dict[str, List[str]],
    max_negatives_per_positive: int = 5,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    Sample hard negatives from candidate pairs that are NOT true matches.
    
    Hard negatives are candidate pairs generated by blocking/retrieval
    (i.e. they are plausible matches) but are actually non-matches.
    These are much more informative than random negatives.
    """
    rng = np.random.RandomState(seed)
    negatives = []

    for s1_id, cand_ids in candidates.items():
        true_matches = ground_truth.get(s1_id, set())
        false_cands = [c for c in cand_ids if c not in true_matches]

        if not false_cands:
            continue

        # Sample up to max_negatives_per_positive
        n_pos = max(len(true_matches), 1)
        n_neg = min(len(false_cands), n_pos * max_negatives_per_positive)
        sampled = rng.choice(false_cands, size=n_neg, replace=False)

        for cid in sampled:
            negatives.append((s1_id, cid))

    return negatives


def prepare_training_data(
    pairs_df: pd.DataFrame,
    features: np.ndarray,
    ground_truth: Dict[str, set],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split feature matrix into match and non-match groups.
    
    Returns (X_match, X_nonmatch, labels).
    """
    labels = np.zeros(len(pairs_df), dtype=int)
    for i, row in pairs_df.iterrows():
        s1_id = row["s1_id"]
        cand_id = row["cand_id"]
        if cand_id in ground_truth.get(s1_id, set()):
            labels[i] = 1

    X_match = features[labels == 1]
    X_nonmatch = features[labels == 0]

    return X_match, X_nonmatch, labels


if __name__ == "__main__":
    print("Fellegi-Sunter model module.")
    print(f"Features: {N_FEATURES}")
    print("Import and call FellegiSunterModel().fit() / .score()")
