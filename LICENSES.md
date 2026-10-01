# LICENSES.md — Dependency and Model Licenses

## This Project
- **License:** MIT
- **Model:** Fellegi-Sunter probabilistic record linkage (no pre-trained weights, no neural network)
- **Parameters:** Feature weights estimated from training data (~400 bin probabilities)

## Dependencies

| Package | License | Purpose |
|---------|---------|---------|
| pandas | BSD-3-Clause | Data loading and manipulation |
| numpy | BSD-3-Clause | Numerical computation |
| scipy | BSD-3-Clause | Sparse matrix operations |
| scikit-learn | BSD-3-Clause | TF-IDF vectorization |
| rapidfuzz | MIT | String similarity (Jaro-Winkler, edit distance) |
| python-Levenshtein | GPL-2.0+ | Fast C-backed edit distance |
| Unidecode | GPL-2.0+ | Unicode transliteration |
| joblib | BSD-3-Clause | Model serialization |
| tqdm | MIT/MPL-2.0 | Progress bars |

## Competition Compliance

- Final model: MIT-compatible (Fellegi-Sunter is a statistical method, not a pre-trained model)
- Parameter count: ~400 (bin boundary + probability parameters) — well under 8B limit
- No external data used
- No commercial APIs used
- No pre-trained language models
