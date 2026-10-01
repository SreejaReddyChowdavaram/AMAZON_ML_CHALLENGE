"""
src/config.py — Central configuration for the Amazon ML Challenge 2026 baseline.

All paths, hyperparameters, and constants in one place so every module
stays consistent and nothing is hardcoded deep in utility functions.
"""

import os

# ── Repository root ──────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDENT_RESOURCE = os.path.join(REPO_ROOT, "student_resource")

# ── Data paths (discovered from repository inspection) ───────────────
DATA_DIR = os.path.join(STUDENT_RESOURCE, "dataset")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

TRAIN_S1 = os.path.join(TRAIN_DIR, "train_source1.tsv")
TRAIN_S2 = os.path.join(TRAIN_DIR, "train_source2.tsv")
TRAIN_S3 = os.path.join(TRAIN_DIR, "train_source3.tsv")
TRAIN_GT = os.path.join(TRAIN_DIR, "train_ground_truth.tsv")

TEST_S1 = os.path.join(TEST_DIR, "test_source1.tsv")
TEST_S2 = os.path.join(TEST_DIR, "test_source2.tsv")
TEST_S3 = os.path.join(TEST_DIR, "test_source3.tsv")

# ── Output paths ─────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
CANDIDATE_PAIRS_PATH = os.path.join(OUTPUT_DIR, "candidate_pairs.tsv")
MATCHING_RESULTS_PATH = os.path.join(OUTPUT_DIR, "matching_results.tsv")

# ── Artifact cache paths ─────────────────────────────────────────────
ARTIFACTS_DIR = os.path.join(REPO_ROOT, "artifacts")
ARTIFACT_EDA = os.path.join(ARTIFACTS_DIR, "eda")
ARTIFACT_NORMALIZED = os.path.join(ARTIFACTS_DIR, "normalized")
ARTIFACT_TFIDF = os.path.join(ARTIFACTS_DIR, "tfidf")
ARTIFACT_CANDIDATES = os.path.join(ARTIFACTS_DIR, "candidates")
ARTIFACT_MODELS = os.path.join(ARTIFACTS_DIR, "models")
ARTIFACT_PREDICTIONS = os.path.join(ARTIFACTS_DIR, "predictions")

# ── Experiment log ───────────────────────────────────────────────────
EXPERIMENTS_DIR = os.path.join(REPO_ROOT, "experiments")
EXPERIMENT_LOG = os.path.join(EXPERIMENTS_DIR, "experiment_log.csv")

# ── Schema constants ─────────────────────────────────────────────────
ENTITY_ID = "entity_id"
BUSINESS_NAME = "business_name"
BUSINESS_ADDRESS = "business_address"
COUNTRY = "country"

SOURCE_COLS = [ENTITY_ID, BUSINESS_NAME, BUSINESS_ADDRESS, COUNTRY]

GT_S1_COL = "source1_entity_id"
GT_MATCH_COL = "matched_entity_ids"
CANDIDATE_COL = "candidate_entity_ids"

# ── Retrieval / blocking defaults ────────────────────────────────────
TOP_K_NAME = 25          # candidates from name index
TOP_K_ADDR = 25          # candidates from address index
TOP_K_JOINT = 25         # candidates from joint index
MAX_CANDIDATES = 100     # union cap per S1 entity

# ── TF-IDF defaults ─────────────────────────────────────────────────
TFIDF_NAME_NGRAM_RANGE = (2, 4)      # character n-grams for names
TFIDF_ADDR_NGRAM_RANGE = (2, 4)      # character n-grams for addresses
TFIDF_WORD_NGRAM_RANGE = (1, 2)      # word n-grams
TFIDF_MAX_FEATURES_NAME = 500_000
TFIDF_MAX_FEATURES_ADDR = 500_000

# ── Fellegi-Sunter defaults ──────────────────────────────────────────
FS_M_PRIOR = 0.01        # prior probability of match
FS_U_PRIOR = 0.99        # prior probability of non-match

# ── Thresholding defaults ───────────────────────────────────────────
DEFAULT_THRESHOLD = 0.55
THRESHOLD_SEARCH_MIN = 0.05
THRESHOLD_SEARCH_MAX = 0.95
THRESHOLD_SEARCH_STEPS = 19  # [0.05, 0.10, ..., 0.90, 0.95] in steps of 0.05

# ── Validation ───────────────────────────────────────────────────────
VAL_SPLIT_RATIO = 0.2
RANDOM_SEED = 42

# ── Batch processing (for memory management on large data) ──────────
CHUNK_SIZE = 100_000     # rows to process at a time for normalization
RETRIEVAL_BATCH = 500    # S1 entities per retrieval batch (keeps memory low)


def ensure_dirs():
    """Create all artifact directories if they don't exist."""
    for d in [
        OUTPUT_DIR,
        ARTIFACT_EDA,
        ARTIFACT_NORMALIZED,
        ARTIFACT_TFIDF,
        ARTIFACT_CANDIDATES,
        ARTIFACT_MODELS,
        ARTIFACT_PREDICTIONS,
        EXPERIMENTS_DIR,
    ]:
        os.makedirs(d, exist_ok=True)
