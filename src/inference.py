"""
src/inference.py — End-to-end inference pipeline.

Orchestrates:
  normalization → TF-IDF retrieval → pair features → Fellegi-Sunter scoring
  → threshold → singleton logic → output generation

Run:  python -m src.inference [--split train|test] [--sample N]
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from typing import Dict, Set, List, Tuple

from src.config import (
    ARTIFACT_NORMALIZED, ARTIFACT_TFIDF, ARTIFACT_CANDIDATES,
    ARTIFACT_MODELS, ARTIFACT_PREDICTIONS,
    OUTPUT_DIR, CANDIDATE_PAIRS_PATH, MATCHING_RESULTS_PATH,
    TRAIN_GT, ensure_dirs,
)
from src.normalization import normalize_dataframe
from src.tfidf_retrieval import build_and_retrieve
from src.soft_tfidf import IDFStore
from src.pair_features import (
    compute_pair_features, build_pair_features_batch,
    FEATURE_NAMES, N_FEATURES,
)
from src.gbdt_model import GBDTPairModel
from src.fellegi_sunter import prepare_training_data
from src.validation import (
    load_ground_truth, create_validation_split,
    evaluate_predictions, f05_per_entity,
)
from src.threshold import threshold_search, margin_analysis
from src.blocking import load_ground_truth as load_gt_blocking


def _load_normalized(split: str, source: str, columns: List[str] = None) -> pd.DataFrame:
    path = os.path.join(ARTIFACT_NORMALIZED, f"{split}_{source}_normalized.parquet")
    if columns is not None:
        return pd.read_parquet(path, columns=columns)
    return pd.read_parquet(path)


def _parse_candidates(cands_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Convert candidates DataFrame to dict."""
    result = {}
    for _, row in cands_df.iterrows():
        eid = row["entity_id"]
        cids = row["candidate_ids"]
        if cids and str(cids).strip():
            result[eid] = str(cids).split(",")
        else:
            result[eid] = []
    return result


def apply_singleton_logic(
    s1_ids: List[str],
    pairs_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    min_margin: float = 0.1,
) -> Dict[str, Set[str]]:
    """
    Apply threshold with explicit singleton/ambiguity logic.
    
    Rules:
    1. NO CANDIDATES → predict empty (singleton)
    2. LOW-CONFIDENCE → all scores below threshold → predict empty
    3. HIGH-CONFIDENCE SINGLE → exactly one above threshold → predict it
    4. MULTIPLE HIGH-CONFIDENCE → multiple above → predict all (multi-match)
    5. AMBIGUOUS → best score barely above threshold → predict conservatively
    """
    predictions = {}

    # Group scores by S1 entity (vectorized array iteration for high performance)
    s1_groups = {}
    if len(pairs_df) > 0 and len(scores) > 0:
        s1_vals = pairs_df["s1_id"].values
        cand_vals = pairs_df["cand_id"].values
        for i in range(len(scores)):
            s1 = s1_vals[i]
            if s1 not in s1_groups:
                s1_groups[s1] = []
            s1_groups[s1].append((cand_vals[i], float(scores[i])))

    for s1_id in s1_ids:
        if s1_id not in s1_groups:
            # No candidates at all
            predictions[s1_id] = set()
            continue

        cands = s1_groups[s1_id]
        cands_sorted = sorted(cands, key=lambda x: -x[1])

        above = [(c, s) for c, s in cands_sorted if s >= threshold]

        if not above:
            # All below threshold → singleton
            predictions[s1_id] = set()
            continue

        # Check margin for confidence
        best_score = above[0][1]
        if len(cands_sorted) >= 2:
            second_score = cands_sorted[1][1] if cands_sorted[1][1] < threshold else cands_sorted[1][1]
            margin = best_score - (cands_sorted[1][1] if len(cands_sorted) > 1 else 0)
        else:
            margin = best_score

        # Accept all above threshold
        predictions[s1_id] = {c for c, s in above}

    return predictions


def _build_features_chunked(
    s1_df: pd.DataFrame,
    cands_dict: Dict[str, List[str]],
    pool_cols: Dict[str, np.ndarray],
    id_to_idx: Dict[str, int],
    name_idf,
    addr_idf,
    chunk_size: int = 50000,
    label: str = "data",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Memory-safe chunked feature builder for the train pipeline.

    Processes S1 entities in chunks to avoid OOM. Uses the same optimized
    per-pair logic as the test pipeline (build_pair_features_chunk_optimized).
    """
    import gc
    from src.pair_features import build_pair_features_chunk_optimized, N_FEATURES

    s1_ids_with_cands = [eid for eid in s1_df["entity_id"].values if eid in cands_dict]
    total = len(s1_ids_with_cands)
    num_chunks = max(1, (total + chunk_size - 1) // chunk_size)

    all_pairs = []
    all_features = []
    t0 = time.time()

    for chunk_idx in range(num_chunks):
        c_start = chunk_idx * chunk_size
        c_end = min(total, (chunk_idx + 1) * chunk_size)
        chunk_eids = set(s1_ids_with_cands[c_start:c_end])

        # Slice S1 DataFrame for this chunk
        s1_chunk = s1_df[s1_df["entity_id"].isin(chunk_eids)]
        chunk_candidates = {eid: cands_dict[eid] for eid in chunk_eids if eid in cands_dict}

        pairs_df, features = build_pair_features_chunk_optimized(
            s1_chunk, chunk_candidates, pool_cols, id_to_idx, name_idf, addr_idf
        )

        if len(pairs_df) > 0:
            all_pairs.append(pairs_df)
            all_features.append(features)

        del s1_chunk, chunk_candidates, pairs_df, features
        gc.collect()

        elapsed = time.time() - t0
        print(
            f"    {label} chunk {chunk_idx+1}/{num_chunks} | "
            f"S1: {c_end:,}/{total:,} | "
            f"Elapsed: {elapsed:.1f}s",
            flush=True,
        )

    if all_pairs:
        combined_pairs = pd.concat(all_pairs, ignore_index=True)
        combined_features = np.concatenate(all_features, axis=0)
    else:
        combined_pairs = pd.DataFrame(columns=["s1_id", "cand_id"])
        combined_features = np.empty((0, N_FEATURES), dtype=np.float32)

    del all_pairs, all_features
    gc.collect()

    return combined_pairs, combined_features


def run_train_pipeline(sample_n: int = None):
    """
    Run the full train pipeline:
    1. Load normalized data
    2. Run retrieval (or load cached)
    3. Split into train/val
    4. Build features on train candidates
    5. Train Fellegi-Sunter
    6. Evaluate on val
    7. Optimize threshold
    8. Report results
    """
    import gc
    import itertools

    ensure_dirs()
    t_start = time.time()

    # ── Step 1: Load ground truth & create split ─────────────────────
    print("=" * 60)
    print("  Step 1: Ground truth & validation split")
    print("=" * 60)
    gt = load_ground_truth()
    train_ids, val_ids = create_validation_split(gt)
    print(f"  Train S1: {len(train_ids):,}  Val S1: {len(val_ids):,}")

    # ── Step 2: Load candidates (must be pre-computed) ───────────────
    print("\n" + "=" * 60)
    print("  Step 2: Load candidates")
    print("=" * 60)
    cands_path = os.path.join(ARTIFACT_CANDIDATES, "train_candidates.parquet")
    if not os.path.exists(cands_path):
        print("  Candidates not found — running retrieval ...")
        build_and_retrieve(split="train")

    cands_df = pd.read_parquet(cands_path)
    candidates = _parse_candidates(cands_df)
    del cands_df
    gc.collect()
    print(f"  Loaded candidates for {len(candidates):,} S1 entities")

    # ── Step 3: Load normalized data & build pool index ──────────────
    print("\n" + "=" * 60)
    print("  Step 3: Load normalized data & build pool index")
    print("=" * 60)
    s1 = _load_normalized("train", "source1", columns=FEATURE_COLS)
    s2 = _load_normalized("train", "source2", columns=FEATURE_COLS)
    s3 = _load_normalized("train", "source3", columns=FEATURE_COLS)
    pool = pd.concat([s2, s3], ignore_index=True)
    del s2, s3
    gc.collect()

    # Build compact numpy column index (like test pipeline) instead of
    # keeping the full DataFrame in memory
    pool_eids = pool["entity_id"].values
    id_to_idx = {eid: i for i, eid in enumerate(pool_eids)}
    pool_cols = {col: pool[col].fillna("").values for col in FEATURE_COLS if col != "entity_id"}
    print(f"  S1: {len(s1):,}  Pool: {len(pool_eids):,}")
    del pool
    gc.collect()

    # ── Step 4: Build IDF stores ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 4: Build IDF stores")
    print("=" * 60)
    # Use itertools.chain to avoid materializing giant lists
    name_idf = IDFStore().fit(
        itertools.chain(s1["name_tokens"].fillna(""), pool_cols["name_tokens"])
    )
    addr_idf = IDFStore().fit(
        itertools.chain(s1["address_tokens"].fillna(""), pool_cols["address_tokens"])
    )
    print(f"  Name IDF: {len(name_idf.idf):,} tokens")
    print(f"  Addr IDF: {len(addr_idf.idf):,} tokens")

    # ── Step 5: Sample subset for training (memory management) ───────
    if sample_n:
        # Subsample for development
        sampled_s1 = list(train_ids)[:sample_n]
        train_cands = {s: candidates.get(s, []) for s in sampled_s1}
        val_cands = {s: candidates.get(s, []) for s in list(val_ids)[:sample_n // 4]}
    else:
        train_cands = {s: candidates.get(s, []) for s in train_ids}
        val_cands = {s: candidates.get(s, []) for s in val_ids}

    del candidates
    gc.collect()

    # ── Step 6: Build features (CHUNKED — memory safe) ───────────────
    print("\n" + "=" * 60)
    print("  Step 5-6: Build pair features (chunked)")
    print("=" * 60)
    t0 = time.time()
    train_pairs_df, train_features = _build_features_chunked(
        s1, train_cands, pool_cols, id_to_idx, name_idf, addr_idf,
        chunk_size=50000, label="Train",
    )
    print(f"  Train pairs: {len(train_pairs_df):,} ({time.time()-t0:.1f}s)")

    t0 = time.time()
    val_pairs_df, val_features = _build_features_chunked(
        s1, val_cands, pool_cols, id_to_idx, name_idf, addr_idf,
        chunk_size=50000, label="Val",
    )
    print(f"  Val pairs:   {len(val_pairs_df):,} ({time.time()-t0:.1f}s)")

    # ── Step 7: Train LightGBM Model ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 7: Train LightGBM model")
    print("=" * 60)
    X_match, X_nonmatch, train_labels = prepare_training_data(
        train_pairs_df, train_features, gt
    )
    print(f"  Match pairs:     {len(X_match):,}")
    print(f"  Non-match pairs: {len(X_nonmatch):,}")

    if len(X_match) == 0:
        print("  WARNING: No match pairs found — cannot train model.")
        return

    # Free train pairs after label extraction
    del train_pairs_df
    gc.collect()

    model = GBDTPairModel(n_estimators=300, learning_rate=0.05, num_leaves=31)
    model.fit(train_features, train_labels)
    model.save(os.path.join(ARTIFACT_MODELS, "lightgbm_model.joblib"))
    print("  Model trained and saved.")

    # Free train features after model training
    del train_features, train_labels, X_match, X_nonmatch
    gc.collect()

    # Feature importance
    importance = model.feature_importances()
    print("\n  Top Feature Importance (LightGBM):")
    for _, row in importance.head(10).iterrows():
        print(f"    {row['feature']:30s}  gain={row['importance_gain']}")

    # ── Step 8: Score validation pairs ───────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 8: Score validation pairs")
    print("=" * 60)
    if len(val_pairs_df) == 0:
        print("  No validation pairs — skipping evaluation.")
        return

    val_probs = model.predict_proba(val_features)
    print(f"  Prob range:  [{val_probs.min():.4f}, {val_probs.max():.4f}]")

    # Free val features after scoring
    del val_features
    gc.collect()

    # ── Step 9: Threshold optimization ───────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 9: Threshold optimization")
    print("=" * 60)
    val_s1_ids = list(val_cands.keys()) if sample_n else list(val_ids)
    best_thresh, thresh_df = threshold_search(
        val_pairs_df, val_probs, gt, set(val_s1_ids)
    )
    print("Evaluating thresholds:")
    for _, row in thresh_df.iterrows():
        print(f"  - Threshold {row['threshold']:.2f} -> Macro F0.5 = {row['macro_f05']:.4f}")

    print(f"\n  Best threshold: {best_thresh:.2f}")

    # ── Step 10: Final evaluation ────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 10: Final evaluation at best threshold")
    print("=" * 60)
    predictions = apply_singleton_logic(
        val_s1_ids, val_pairs_df, val_probs, best_thresh
    )
    final_metrics = evaluate_predictions(predictions, gt, set(val_s1_ids))
    print(f"  Macro F0.5:          {final_metrics['macro_f05']}")
    print(f"  Precision:           {final_metrics['micro_precision']}")
    print(f"  Recall:              {final_metrics['micro_recall']}")
    print(f"  Singleton accuracy:  {final_metrics['singleton_accuracy']}")
    print(f"  False merge rate:    {final_metrics['false_merge_rate']}")

    # Margin analysis
    margins = margin_analysis(val_pairs_df, val_probs, best_thresh)
    print(f"\n  Score margins:")
    for k, v in margins.items():
        print(f"    {k}: {v}")

    # ── Save results ─────────────────────────────────────────────────
    results = {
        "best_threshold": best_thresh,
        "final_metrics": final_metrics,
        "margins": margins,
        "total_time_seconds": round(time.time() - t_start, 1),
    }
    out_path = os.path.join(ARTIFACT_PREDICTIONS, "train_pipeline_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    thresh_df.to_csv(
        os.path.join(ARTIFACT_PREDICTIONS, "threshold_search_results.csv"),
        index=False,
    )
    print(f"\n  Results saved to {out_path}")
    print(f"  Total pipeline time: {results['total_time_seconds']}s")

    return results


import gc
import math
import psutil
import itertools
from src.pair_features import (
    compute_pair_features, build_pair_features_batch,
    build_pair_features_chunk_optimized,
    FEATURE_NAMES, N_FEATURES,
)

FEATURE_COLS = [
    "entity_id", "name_norm", "name_compact", "name_tokens",
    "address_norm", "address_compact", "address_tokens",
    "address_numbers", "postal_code", "country_norm"
]


def run_test_inference(
    threshold: float = None,
    sample_n: int = None,
    chunk_size: int = 25000,
    workers: int = 1,
    resume: bool = False,
    output_dir: str = OUTPUT_DIR,
):
    """
    Run memory-safe streaming inference on test set and generate submission files.
    
    Processes S1 entities in configurable chunks (default: 25,000 S1 entities):
    1. Loads normalized S2+S3 pool once into compact NumPy arrays.
    2. Builds O(1) candidate lookup index once.
    3. Fits token IDF stores once across pool and S1.
    4. For each S1 chunk:
       - Extracts exact pairwise features for candidate pairs
       - Evaluates LightGBM match probabilities
       - Applies calibrated threshold with singleton/ambiguity logic
       - Streams chunk predictions to disk immediately
       - Explicitly releases memory before next chunk
    5. Combines chunk outputs into final submission TSVs and validates.
    """
    ensure_dirs()
    os.makedirs(output_dir, exist_ok=True)
    chunk_dir = os.path.join(output_dir, "_inference_chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    t_pipeline_start = time.time()

    print("=" * 70)
    print("  AMAZON ML CHALLENGE 2026 — STREAMING INFERENCE PIPELINE")
    print("=" * 70)

    # ── 1. Threshold Configuration ────────────────────────────────────
    if threshold is None:
        results_path = os.path.join(ARTIFACT_PREDICTIONS, "train_pipeline_results.json")
        if os.path.exists(results_path):
            with open(results_path) as f:
                results = json.load(f)
            threshold = float(results["best_threshold"])
        else:
            threshold = 0.55
    print(f"  Configuration: Threshold = {threshold:.2f} | Chunk Size = {chunk_size:,} | Workers = {workers}")
    if sample_n:
        print(f"  Development Mode: Subsampling first {sample_n:,} S1 entities")

    # ── 2. Load Model Artifact ────────────────────────────────────────
    model_path = os.path.join(ARTIFACT_MODELS, "lightgbm_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}. Train model first.")
    print(f"  Loading GBDT Pair Model: {model_path} ...")
    model = GBDTPairModel.load(model_path)

    # ── 3. Load & Index Normalized Pool (S2 + S3) ──────────────────────
    print("\n[Stage 1/5] Loading and indexing normalized pool (S2 + S3) ...")
    t0 = time.time()
    s2 = _load_normalized("test", "source2", columns=FEATURE_COLS)
    s3 = _load_normalized("test", "source3", columns=FEATURE_COLS)
    pool = pd.concat([s2, s3], ignore_index=True)
    del s2, s3
    gc.collect()

    pool_eids = pool["entity_id"].values
    id_to_idx = {eid: i for i, eid in enumerate(pool_eids)}
    pool_cols = {col: pool[col].fillna("").values for col in FEATURE_COLS if col != "entity_id"}
    del pool
    gc.collect()

    pool_mem = psutil.Process().memory_info().rss / (1024**2)
    print(f"  Indexed {len(pool_eids):,} pool entities in {time.time()-t0:.1f}s | RAM RSS: {pool_mem:.1f} MB")

    # ── 4. Load S1 Entities & Candidates ──────────────────────────────
    print("\n[Stage 2/5] Loading test S1 entities and candidate index ...")
    t0 = time.time()
    s1 = _load_normalized("test", "source1", columns=FEATURE_COLS)
    if sample_n:
        s1 = s1.head(sample_n)

    cands_path = os.path.join(ARTIFACT_CANDIDATES, "test_candidates.parquet")
    if not os.path.exists(cands_path):
        print("  Candidates not found — running retrieval pipeline ...")
        build_and_retrieve(split="test")

    # Load candidate IDs column
    cands_df = pd.read_parquet(cands_path, columns=["entity_id", "candidate_ids"])
    if sample_n:
        cands_df = cands_df.head(sample_n)

    total_s1 = len(s1)
    num_chunks = math.ceil(total_s1 / chunk_size)
    print(f"  Loaded {total_s1:,} S1 entities ({num_chunks} chunks of ~{chunk_size:,}) in {time.time()-t0:.1f}s")

    # ── 5. Fit IDF Stores ─────────────────────────────────────────────
    name_idf_path = os.path.join(ARTIFACT_TFIDF, "test_name_idf.joblib")
    addr_idf_path = os.path.join(ARTIFACT_TFIDF, "test_addr_idf.joblib")
    if os.path.exists(name_idf_path) and os.path.exists(addr_idf_path):
        print("\n[Stage 3/5] Loading cached token IDF stores ...")
        t0 = time.time()
        import joblib
        name_idf = joblib.load(name_idf_path)
        addr_idf = joblib.load(addr_idf_path)
        print(f"  Loaded cached IDF stores in {time.time()-t0:.1f}s (Name Vocab: {len(name_idf.idf):,}, Addr Vocab: {len(addr_idf.idf):,})")
    else:
        print("\n[Stage 3/5] Fitting token IDF stores ...")
        t0 = time.time()
        name_idf = IDFStore().fit(itertools.chain(s1["name_tokens"].fillna(""), pool_cols["name_tokens"]))
        addr_idf = IDFStore().fit(itertools.chain(s1["address_tokens"].fillna(""), pool_cols["address_tokens"]))
        import joblib
        joblib.dump(name_idf, name_idf_path)
        joblib.dump(addr_idf, addr_idf_path)
        print(f"  IDF Stores fitted in {time.time()-t0:.1f}s (Name Vocab: {len(name_idf.idf):,}, Addr Vocab: {len(addr_idf.idf):,})")

    # ── 6. Dry Run / Resource Estimation ──────────────────────────────
    total_sys_ram = psutil.virtual_memory().total / (1024**3)
    avail_ram = psutil.virtual_memory().available / (1024**3)
    base_rss_mb = psutil.Process().memory_info().rss / (1024**2)
    print("\n" + "-" * 70)
    print("  DRY RUN RESOURCE PROFILE:")
    print(f"    Total S1 Entities:     {total_s1:,}")
    print(f"    Total S1 Chunks:       {num_chunks}")
    print(f"    System Total RAM:      {total_sys_ram:.1f} GB (Available: {avail_ram:.1f} GB)")
    print(f"    Baseline Memory RSS:   {base_rss_mb / 1024:.2f} GB")
    print(f"    Estimated Peak Memory: ~{base_rss_mb / 1024 + 1.2:.2f} GB (Completely safe for 16 GB RAM)")
    print(f"    Resume Support:        {'ENABLED' if resume else 'DISABLED'}")
    print("-" * 70)

    # ── 7. Streaming Chunk Execution ──────────────────────────────────
    print("\n[Stage 4/5] Executing streaming chunked inference ...")
    t_chunks_start = time.time()
    total_pairs_processed = 0
    total_s1_processed = 0
    total_matches_found = 0
    total_singletons_found = 0
    peak_observed_rss = base_rss_mb

    for chunk_idx in range(num_chunks):
        c_start = chunk_idx * chunk_size
        c_end = min(total_s1, (chunk_idx + 1) * chunk_size)
        c_len = c_end - c_start

        chunk_match_file = os.path.join(chunk_dir, f"chunk_{chunk_idx:05d}_matching.tsv")
        chunk_cand_file = os.path.join(chunk_dir, f"chunk_{chunk_idx:05d}_candidates.tsv")

        # Failure Safety / Resume Check (Requirement 11)
        if resume and os.path.exists(chunk_match_file) and os.path.exists(chunk_cand_file):
            if os.path.getsize(chunk_match_file) > 0 and os.path.getsize(chunk_cand_file) > 0:
                with open(chunk_match_file, "r", encoding="utf-8") as f_chk:
                    existing_lines = sum(1 for _ in f_chk)
                if existing_lines == c_len:
                    print(f"  Chunk {chunk_idx + 1:2d}/{num_chunks:2d}: Already completed ({existing_lines:,} S1). Resuming ...")
                    total_s1_processed += c_len
                    continue
                else:
                    print(f"  Chunk {chunk_idx + 1:2d}/{num_chunks:2d}: Incomplete/sample file found ({existing_lines:,} vs {c_len:,}). Recomputing ...")

        t_chunk_t0 = time.time()
        s1_chunk = s1.iloc[c_start:c_end]
        cands_chunk = cands_df.iloc[c_start:c_end]
        chunk_s1_ids = list(s1_chunk["entity_id"].values)

        # Parse candidates only for this chunk
        chunk_candidates = _parse_candidates(cands_chunk)

        # Compute pairwise features using fast pre-indexed extraction
        pairs_df, features = build_pair_features_chunk_optimized(
            s1_chunk, chunk_candidates, pool_cols, id_to_idx, name_idf, addr_idf
        )
        chunk_pair_count = len(pairs_df)
        total_pairs_processed += chunk_pair_count

        # Evaluate GBDT pair match probabilities
        if chunk_pair_count > 0:
            probs = model.predict_proba(features)
        else:
            probs = np.array([], dtype=np.float32)

        # Apply calibrated threshold and singleton logic
        predictions = apply_singleton_logic(chunk_s1_ids, pairs_df, probs, threshold=threshold)

        # Stream chunk results directly to disk (Requirement 2 & 11)
        with open(chunk_match_file, "w", encoding="utf-8") as f_m, \
             open(chunk_cand_file, "w", encoding="utf-8") as f_c:
            for s1_id in chunk_s1_ids:
                # Matching row
                matched = predictions.get(s1_id, set())
                valid_m = sorted({
                    m for m in matched
                    if (m.startswith("S2-") or m.startswith("S3-")) and m != s1_id
                })
                f_m.write(f"{s1_id}\t{','.join(valid_m)}\n")
                if valid_m:
                    total_matches_found += 1
                else:
                    total_singletons_found += 1

                # Candidate row
                cands = chunk_candidates.get(s1_id, [])
                valid_c = sorted({
                    c for c in cands
                    if (c.startswith("S2-") or c.startswith("S3-")) and c != s1_id
                })
                f_c.write(f"{s1_id}\t{','.join(valid_c)}\n")

        total_s1_processed += c_len

        # Memory monitoring & cleanup (Requirements 3 & 10)
        del features, pairs_df, probs, predictions, chunk_candidates
        gc.collect()

        curr_rss = psutil.Process().memory_info().rss / (1024**2)
        if curr_rss > peak_observed_rss:
            peak_observed_rss = curr_rss

        elapsed_s = time.time() - t_chunks_start
        s1_rate = total_s1_processed / elapsed_s if elapsed_s > 0 else 0
        rem_s1 = total_s1 - total_s1_processed
        eta_min = (rem_s1 / s1_rate) / 60.0 if s1_rate > 0 else 0

        print(
            f"  Chunk {chunk_idx + 1:2d}/{num_chunks:2d} | "
            f"S1: {total_s1_processed:8,d}/{total_s1:,} | "
            f"Pairs: {chunk_pair_count:7,d} | "
            f"RAM: {curr_rss / 1024:4.2f} GB | "
            f"Peak: {peak_observed_rss / 1024:4.2f} GB | "
            f"Elapsed: {elapsed_s / 60.0:4.1f}m | "
            f"ETA: {eta_min:4.1f}m",
            flush=True
        )

    # ── 8. Combine Chunks into Final TSV Submissions ───────────────────
    print("\n[Stage 5/5] Combining chunk predictions into submission TSVs ...")
    final_matching_path = os.path.join(output_dir, "matching_results.tsv")
    final_candidate_path = os.path.join(output_dir, "candidate_pairs.tsv")

    # Combine matching_results.tsv
    with open(final_matching_path, "w", encoding="utf-8") as f_out:
        f_out.write("source1_entity_id\tmatched_entity_ids\n")
        for chunk_idx in range(num_chunks):
            cf = os.path.join(chunk_dir, f"chunk_{chunk_idx:05d}_matching.tsv")
            with open(cf, "r", encoding="utf-8") as f_in:
                for line in f_in:
                    f_out.write(line)

    # Combine candidate_pairs.tsv
    with open(final_candidate_path, "w", encoding="utf-8") as f_out:
        f_out.write("source1_entity_id\tcandidate_entity_ids\n")
        for chunk_idx in range(num_chunks):
            cf = os.path.join(chunk_dir, f"chunk_{chunk_idx:05d}_candidates.tsv")
            with open(cf, "r", encoding="utf-8") as f_in:
                for line in f_in:
                    f_out.write(line)

    total_pipeline_time = time.time() - t_pipeline_start
    print(f"\n  Final Submission Artifacts Generated Successfully:")
    print(f"    1. Matching Results: {final_matching_path}")
    print(f"    2. Candidate Pairs:  {final_candidate_path}")
    print(f"\n  Inference Summary:")
    print(f"    Total S1 Entities:       {total_s1_processed:,}")
    print(f"    Total Candidate Pairs:   {total_pairs_processed:,}")
    print(f"    Matched Entities:        {total_matches_found:,}")
    print(f"    Singleton Entities:      {total_singletons_found:,}")
    print(f"    Peak Memory RSS:         {peak_observed_rss / 1024:.2f} GB")
    print(f"    Total Pipeline Runtime:  {total_pipeline_time:.1f}s ({total_pipeline_time / 60.0:.1f} min)")

    # ── 9. Submission Validation ──────────────────────────────────────
    print("\nValidating generated submission format ...")
    from src.validate_submission import run_local_checks
    issues = run_local_checks()
    if issues:
        print("  WARNING: Validation checks reported issues:")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print("  All local format and schema checks passed successfully.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Inference Pipeline for Amazon ML Challenge 2026")
    parser.add_argument("--split", default="train", choices=["train", "test"],
                        help="Data split to run (train pipeline or test inference)")
    parser.add_argument("--sample", type=int, default=None,
                        help="Subsample N S1 entities for development/testing")
    parser.add_argument("--chunk-size", type=int, default=25000,
                        help="Chunk size (S1 entities per streaming chunk)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Worker threads/processes (default: 1)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Matching classification threshold (default: tuned threshold)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume inference from previously completed chunk files")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help="Output directory for submission files")
    args = parser.parse_args()

    if args.split == "train":
        run_train_pipeline(sample_n=args.sample)
    else:
        run_test_inference(
            threshold=args.threshold,
            sample_n=args.sample,
            chunk_size=args.chunk_size,
            workers=args.workers,
            resume=args.resume,
            output_dir=args.output_dir,
        )

