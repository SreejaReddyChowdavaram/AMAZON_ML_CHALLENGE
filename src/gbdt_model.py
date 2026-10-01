"""
src/gbdt_model.py — LightGBM Pair Classifier for Record Linkage.

Trains a precision-optimized Gradient Boosted Decision Tree (LightGBM)
on pairwise features with threshold tuning for Macro F0.5.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, Set, List, Tuple
import lightgbm as lgb
from joblib import dump, load

from src.pair_features import FEATURE_NAMES, N_FEATURES
from src.config import ARTIFACT_MODELS, ensure_dirs

class GBDTPairModel:
    """
    LightGBM Binary Classifier for (S1, Candidate) pair matching.
    """
    def __init__(
        self,
        n_estimators: int = 350,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
    ):
        self.params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        self.clf = lgb.LGBMClassifier(**self.params)
        self.feature_names = FEATURE_NAMES
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, eval_set=None):
        """Train LightGBM classifier."""
        t0 = time.time()
        print(f"  Training LightGBM on {len(X):,} pairs (Positives: {int(y.sum()):,}, Negatives: {int(len(y)-y.sum()):,}) ...")
        self.clf.fit(X, y)
        self.is_fitted = True
        print(f"  LightGBM trained in {time.time()-t0:.2f}s")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return match probability array of shape (n_samples,)."""
        assert self.is_fitted, "Model must be fitted first."
        probs = self.clf.predict_proba(X)[:, 1]
        return probs

    def feature_importances(self) -> pd.DataFrame:
        """Return feature importance dataframe."""
        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance_gain": self.clf.feature_importances_,
        }).sort_values("importance_gain", ascending=False)
        return df

    def save(self, path: str):
        ensure_dirs()
        dump(self, path)
        print(f"  Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "GBDTPairModel":
        return load(path)
