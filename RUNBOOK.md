# RUNBOOK.md — Step-by-step reproduction guide

## Prerequisites

- Python 3.11+
- ~16 GB RAM recommended (dataset is ~2 GB total)
- No GPU required

## Full Pipeline Commands

```bash
# From repository root: c:\Users\SREEJA\Desktop\Amazon-ML-Challenge-

# 0. Install dependencies
pip install -r requirements.txt

# 1. EDA (profiles all files, ~5-10 min)
python -m src.eda_report

# 2. Normalize all source files (~15-30 min for full dataset)
python -m src.normalization

# 3. Exact-match baselines — EXP-001
python -m src.blocking

# 4. TF-IDF retrieval on train — EXP-002..004
python -m src.tfidf_retrieval --split train

# 5. Train pipeline with development subsample (fast iteration)
python -m src.inference --split train --sample 10000

# 6. Train pipeline on full data
python -m src.inference --split train

# 7. TF-IDF retrieval on test
python -m src.tfidf_retrieval --split test

# 8. Test inference
python -m src.inference --split test

# 9. Validate submission
python -m src.validate_submission
```

## Development Workflow

For fast iteration, use `--sample N`:
```bash
python -m src.inference --split train --sample 5000
```
This processes only 5000 S1 entities instead of 2.2M.

## Output Files

- `output/matching_results.tsv` — Final matches (upload to leaderboard)
- `output/candidate_pairs.tsv` — Candidate set from blocking

## Artifact Cache

All intermediate results are cached in `artifacts/`:
- `artifacts/normalized/` — Parquet files with normalized columns
- `artifacts/tfidf/` — Vectorizers and sparse matrices
- `artifacts/candidates/` — Candidate lists per S1 entity
- `artifacts/models/` — Trained Fellegi-Sunter model
- `artifacts/predictions/` — Threshold search results
- `artifacts/eda/` — EDA reports

Delete `artifacts/` to force full recomputation.
