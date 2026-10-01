# AGENTS.md — Agent Coordination for Amazon ML Challenge 2026

## Active Agents

### Claude Opus (Lead ML Engineer — Baseline Track)
- **Scope:** TF-IDF + Fellegi-Sunter probabilistic record linkage
- **Constraints:** No neural models, no gradient boosting as primary model
- **Current task:** Building initial pipeline, running EDA

### Codex (Engineering Support)
- **Scope:** Infrastructure, utilities, reproducibility
- **Constraints:** Do not modify model architecture decisions

## Coordination Rules

1. **Never auto-submit** to the leaderboard — human approval required
2. **Never fabricate** results — all metrics must come from actual runs
3. **Never overwrite** another track's branch
4. **Always validate** submission format before declaring output ready
5. **Always log** experiments to `experiments/experiment_log.csv`

## File Ownership

| Module | Primary Owner |
|--------|--------------|
| src/normalization.py | Claude Opus |
| src/tfidf_retrieval.py | Claude Opus |
| src/soft_tfidf.py | Claude Opus |
| src/fellegi_sunter.py | Claude Opus |
| src/pair_features.py | Claude Opus |
| src/threshold.py | Claude Opus |
| src/config.py | Codex |
| src/blocking.py | Codex |
| src/validation.py | Shared |
| src/inference.py | Shared |
| src/submission.py | Codex |
| src/validate_submission.py | Codex |
