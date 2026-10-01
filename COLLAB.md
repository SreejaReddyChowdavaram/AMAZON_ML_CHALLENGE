                         ME
                          │
                          ▼
                     COLLAB.md
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
       CLAUDE OPUS                   CODEX
       ML Research               Engineering
             │                         │
             └────────────┬────────────┘
                          ▼
                       EXPERIMENT
                          │
                          ▼
                        EDA
                          │
                          ▼
              TSV NORMALIZATION
                          │
                          ▼
             CHARACTER + WORD TF-IDF
                          │
                          ▼
              TOP-K CANDIDATE RETRIEVAL
                          │
                          ▼
          PROBABILISTIC LINKAGE FEATURES
                          │
                          ▼
             FELLEGI-SUNTER SCORING
                          │
                          ▼
              THRESHOLD + SCORE MARGIN
                          │
                          ▼
             0 / 1 / MULTIPLE MATCHES
                          │
                          ▼
               VALIDATION + F0.5
                          │
                          ▼
                    ERROR ANALYSIS
                          │
                          ▼
                    HUMAN DECISION
                    /              \
                   ▼                ▼
                KEEP              REJECT
                   │
                   ▼
             FINAL TEST PIPELINE
                   │
                   ▼
      candidate_pairs.tsv
      matching_results.tsv
                   │
                   ▼
        validate_submission.py
                   │
                   ▼
                 SUBMIT