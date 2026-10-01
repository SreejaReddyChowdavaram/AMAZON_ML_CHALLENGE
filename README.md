# Amazon ML Challenge 2026 — Entity Resolution & Record Linkage Pipeline

## High-Performance Multi-Channel Retrieval & GBDT Reranking Architecture

This repository contains the end-to-end Machine Learning pipeline for large-scale **Entity Resolution (Record Linkage)** in the Amazon ML Challenge 2026. The goal is to accurately link query entities from **Source 1** (~2.2M entities) to matching entities in a massive combined pool of **Source 2** (~5.0M) and **Source 3** (~5.3M) entities, or classify them as **singletons** (no match) when no true counterpart exists.

The system is engineered to solve two primary challenges:
1. **Extreme Scale**: Matching 2.2M queries against 10.3M candidates ($>2.2 \times 10^{13}$ possible pairs) under strict consumer-grade memory constraints (16 GB RAM).
2. **Precision-First Metric**: Optimized directly for **Macro $F_{0.5}$** per Source-1 entity, where Precision is weighted **2× as heavily as Recall** to penalize false merges.

---

## Architecture Overview

```
                      Source 1 (2.2M Queries)              Source 2 & Source 3 (10.3M Pool)
                                │                                          │
                                ▼                                          ▼
                ┌──────────────────────────────────────────────────────────────────┐
                │             STAGE 1: MULTI-VIEW TEXT NORMALIZATION               │
                │  - Unicode canonicalization, punctuation cleaning, lowercase     │
                │  - Legal suffix stripping & directional expansion                │
                │  - Numerical anchor isolation (street numbers, postal codes)     │
                │  - Language-agnostic open-set country canonicalization           │
                └─────────────────────────────────┬────────────────────────────────┘
                                                  │
                                                  ▼
                ┌──────────────────────────────────────────────────────────────────┐
                │          STAGE 2: 8-CHANNEL HIGH-RECALL RETRIEVAL                │
                │  - Exact Name & Address compact hashes                           │
                │  - Rare token & token-frequency inverse indexes                  │
                │  - 5-char and 6-char prefix index                                │
                │  - Dual joint anchors: (street number + name), (postal + name)   │
                │  - Character 4-grams (typo tolerance) + Country compatibility    │
                │  - Pruning factor: 99.999% reduction (10.3M → ~10-25 candidates) │
                └─────────────────────────────────┬────────────────────────────────┘
                                                  │
                                                  ▼
                ┌──────────────────────────────────────────────────────────────────┐
                │           STAGE 3: 26-DIMENSIONAL PAIRWISE FEATURES              │
                │  - Name: Levenshtein edit sim, token sort, Jaccard, rare overlap │
                │  - Address: Number agreement, postal agreement, char/token sim   │
                │  - Global: Soft-TF-IDF token scores over 2.7M vocabulary items   │
                │  - Country: Exact agreement, missingness indicators              │
                │  - Cross-Field: Non-linear strong/weak agreement interactions    │
                └─────────────────────────────────┬────────────────────────────────┘
                                                  │
                                                  ▼
                ┌──────────────────────────────────────────────────────────────────┐
                │           STAGE 4: GBDT PAIR CLASSIFIER (LightGBM)               │
                │  - Fast gradient-boosted decision tree ensemble (300+ estimators)│
                │  - Captures complex non-linear attribute feature interactions   │
                │  - Outputs calibrated match probabilities P(Match | x)           │
                └─────────────────────────────────┬────────────────────────────────┘
                                                  │
                                                  ▼
                ┌──────────────────────────────────────────────────────────────────┐
                │       STAGE 5: MACRO F0.5 THRESHOLDING & SINGLETON LOGIC         │
                │  - Grid search threshold optimization targeting Macro F0.5       │
                │  - Explicit singleton handling: predicts empty if below threshold│
                │  - Ambiguity & margin gating: filters unconfident edge cases     │
                │  - Multi-match support: accepts multiple high-confidence targets │
                └─────────────────────────────────┬────────────────────────────────┘
                                                  │
                                                  ▼
                ┌──────────────────────────────────────────────────────────────────┐
                │        STAGE 6: STREAMING CHUNKED INFERENCE & RESUMPTION         │
                │  - Memory-safe chunked execution (25,000 S1 entities per chunk)  │
                │  - Pre-indexed O(1) NumPy pool lookups (Peak RSS < 6 GB RAM)     │
                │  - Incremental disk streaming with crash recovery (--resume)     │
                │  - Automatic validation against official TSV submission schemas  │
                └──────────────────────────────────────────────────────────────────┘
```

---

## Detailed Architecture Components

### 1. Multi-View Normalization (`src/normalization.py`)
Entity matching often fails when raw strings differ by formatting, corporate abbreviations, or punctuation. The normalization module computes multiple complementary representations without destroying raw information:
- **`name_norm` / `address_norm`**: Standardized lowercase strings with punctuation removed and common legal suffixes (`corp`, `inc`, `ltd`, `pvt`, `co`) and directional tokens (`n`, `s`, `e`, `w`) expanded or cleaned.
- **`name_compact` / `address_compact`**: Stripped of all whitespace and non-alphanumeric characters for instantaneous exact and prefix matching.
- **`name_tokens` / `address_tokens`**: Tokenized and whitespace-delimited word sequences.
- **`address_numbers`**: Isolated numeric sequences from street addresses (critical for disambiguating identical company names located at different street numbers).
- **`postal_code`**: Cleaned postal codes.
- **`country_norm`**: Treated as an **open set** (supporting US, India, France, and any unseen test geographies) without hardcoded assumptions.

### 2. 8-Channel Sparse Inverted Index Retrieval (`src/tfidf_retrieval.py`)
Rather than relying on a single slow similarity metric, candidate retrieval employs an 8-channel sparse inverted index that scores and retrieves high-confidence candidates in under a millisecond per query:
1. **Exact Name Channel**: Direct match on `name_compact` (weight 14.0) and `name_norm` (weight 12.0).
2. **Exact Address Channel**: Direct match on `address_compact` (weight 12.0) and `address_norm` (weight 10.0).
3. **Distinctive Name Tokens**: Token frequency weighting prioritizing rare, high-information business words (weight 1.5 - 10.0).
4. **Distinctive Address Tokens**: Inverted frequency street and locality words (weight 1.2 - 8.0).
5. **Prefix Hashes**: 5-character and 6-character compact name prefixes to catch truncations.
6. **Dual Joint Anchors**:
   - `address_number` + first `name_word` (weight 8.0)
   - `postal_code` + `name_prefix` (weight 9.0)
   - `address_number` + `postal_code` (weight 9.0)
7. **Character 4-Grams**: Typo and spelling mistake recovery (weight 0.8 - 4.0).
8. **Country Compatibility**: Enforces compatible geographic boundaries.

*Performance: Achieves ~90% recall while shrinking the candidate pool from 10.3 million to fewer than 25 candidates per S1 entity.*

### 3. 26-Dimensional Pairwise Feature Engineering (`src/pair_features.py`)
For every surviving candidate pair, an optimized, C-accelerated (via RapidFuzz) 26-dimensional feature vector is generated:

| Category | Features | Description |
| :--- | :--- | :--- |
| **Name Signals (8)** | `name_exact`, `name_char_sim`, `name_token_sort_sim`, `name_token_jaccard`, `name_edit_sim`, `name_common_tokens`, `name_rare_overlap`, `name_length_ratio` | Levenshtein edit distance, RapidFuzz token sorting, rare token set overlap, and character n-gram similarities. |
| **Address Signals (10)** | `addr_exact`, `addr_char_sim`, `addr_token_sort_sim`, `addr_token_jaccard`, `addr_edit_sim`, `addr_number_agreement`, `addr_postal_agreement`, `addr_common_tokens`, `addr_rare_overlap`, `addr_length_ratio` | Fuzzy address similarity, numeric address overlap, postal code matching (supporting missingness), and length ratios. |
| **Country Signals (2)** | `country_exact`, `country_missing` | Exact agreement indicator and missing country flag. |
| **Cross-Field Interactions (4)** | `strong_name_strong_addr`, `strong_name_weak_addr`, `weak_name_strong_addr`, `both_weak` | Non-linear interaction flags capturing composite matching states. |
| **Soft-TF-IDF** | `name_idf`, `addr_idf` | Token rarity weighting fitted across >2.7M vocabulary tokens. |

### 4. GBDT Pair Classifier (`src/gbdt_model.py`)
A tuned **LightGBM Binary Classifier** (`GBDTPairModel`) trained on pairwise feature representations:
- Objective: `binary_logloss`
- Tree structure: `num_leaves=31`, `n_estimators=300`, `learning_rate=0.05`
- Subsampling & Feature Fraction: `subsample=0.8`, `colsample_bytree=0.8` to prevent overfitting on dominant tokens.
- Emits calibrated probability scores $P(\text{Match} \mid \mathbf{x}) \in [0, 1]$ for every candidate pair.

### 5. Macro $F_{0.5}$ Calibrated Thresholding & Singleton Logic (`src/threshold.py`, `src/inference.py`)
Because the competition metric is **Macro $F_{0.5}$**, precision carries twice the weight of recall. The inference engine applies specialized decision logic:
- **Calibrated Threshold Optimization**: Optimal threshold $\tau^*$ is found via a grid search maximizing Macro $F_{0.5}$ on held-out validation pairs.
- **Singleton Handling**: If an entity has no candidates, or all candidates score below $\tau^*$, it is predicted as an empty set (singleton).
- **Ambiguity & Margin Filtering**: Candidate scores must exceed a confidence margin to prevent false merges when multiple weak candidates are present.
- **Multi-Match Resolution**: When multiple candidates independently exceed high-confidence thresholds (e.g. true duplicates in Source 2 and Source 3), all valid matches are emitted.

### 6. Streaming Memory-Safe Inference Engine (`src/inference.py`)
Processing 10.3 million candidate entities on consumer hardware (16 GB RAM) typically triggers Out-Of-Memory (OOM) crashes. Our streaming inference architecture guarantees constant memory consumption:
- **Pre-Indexed NumPy Pool**: The 10.3M pool records are held as flat, contiguous 1D NumPy arrays rather than heavy Python object dictionaries.
- **Streaming Chunks**: Test S1 queries are partitioned into chunks of 25,000 entities. Each chunk extracts features, evaluates GBDT probabilities, applies singleton logic, writes results directly to disk, and runs explicit garbage collection before the next chunk.
- **Fault-Tolerant Resumption (`--resume`)**: If execution is interrupted, completed chunks are preserved and skipped upon restart.
- **Resource Footprint**: Peak observed memory is **< 6.0 GB RAM**, safely operating well within 16 GB machines.

---

## Quick Start Guide

### 1. Environment Setup
```powershell
pip install -r requirements.txt
```

### 2. Exploratory Data Analysis & Normalization
```powershell
# Run data forensics and distribution analysis
python -m src.eda_report

# Generate multi-view normalized Parquet artifacts
python -m src.normalization
```

### 3. Candidate Retrieval (Blocking)
```powershell
# Generate candidate pairs for training set
python -m src.tfidf_retrieval --split train

# Generate candidate pairs for test set
python -m src.tfidf_retrieval --split test
```

### 4. Model Training & Threshold Optimization
Train the LightGBM classifier and compute the optimal Macro $F_{0.5}$ threshold using a representative sample:
```powershell
python -m src.inference --split train --sample 50000
```
*(Artifacts saved to `artifacts/models/lightgbm_model.joblib` and `artifacts/predictions/train_pipeline_results.json`)*.

### 5. Full Streaming Test Inference
Execute memory-safe inference across all test S1 entities:
```powershell
python -m src.inference --split test --resume
```

### 6. Validate Submission Files
Verify schema compliance, column names, entity ID counts, and singleton formats:
```powershell
python -m src.validate_submission
```

---

## Repository Structure

```
src/
├── config.py              # Central paths, hyperparameter configs, directory managers
├── normalization.py       # Multi-view text cleaning, legal suffixes, compact strings
├── tfidf_retrieval.py     # 8-channel high-recall sparse inverted index retriever
├── soft_tfidf.py          # IDFStore token rarity computation and token matching
├── pair_features.py       # 26-feature pairwise feature extractor (RapidFuzz accelerated)
├── gbdt_model.py          # LightGBM pairwise binary classification model wrapper
├── threshold.py           # Macro F0.5 threshold optimization and score margin analysis
├── validation.py          # Validation split creation and official F0.5 metric evaluation
├── inference.py           # End-to-end training and streaming test inference pipelines
├── submission.py          # TSV submission formatting and packaging
├── validate_submission.py # Local format and schema sanity checker
└── eda_report.py          # Exploratory data forensics and missingness reports

artifacts/                 # Cached Parquet files, IDF stores, trained models
output/                    # Final submission files: matching_results.tsv, candidate_pairs.tsv
experiments/               # Experiment tracking and metric logs
```

---

## Submission Output Specifications

The pipeline outputs two tab-separated files in `output/` adhering to the competition requirements:

1. **`output/matching_results.tsv`**:
   - Format: `source1_entity_id\tmatched_entity_ids`
   - Matched IDs are comma-separated (`S2-xxx,S3-yyy`) or left blank for singletons.
2. **`output/candidate_pairs.tsv`**:
   - Format: `source1_entity_id\tcandidate_entity_ids`
   - Retrieved candidate IDs from the multi-channel blocking stage.

---

## Hardware & System Requirements

- **Operating System**: Windows / Linux / macOS
- **Python**: 3.9+ (64-bit)
- **RAM**: Minimum 8 GB, Recommended 16 GB (Peak RSS is strictly bounded under 6 GB during streaming inference).
- **Disk Space**: ~8 GB for raw datasets, intermediate Parquet artifacts, and outputs.

---

## License
MIT License. All algorithms, features, and pipeline code are original implementations.

