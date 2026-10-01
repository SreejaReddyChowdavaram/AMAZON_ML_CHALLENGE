# Methodology: Probabilistic Entity Resolution Pipeline
**Amazon ML Challenge 2026**

---

## 1. Executive Summary & Objective

### What is the Goal?
In real-world e-commerce catalogs and business databases, the exact same real-world entity (e.g., a merchant, company, or store) appears across different databases with conflicting names, misspellings, abbreviated addresses, missing zip codes, or differing formats.

The objective of this challenge is **Entity Resolution (Record Linkage)**:
Given a query entity from **Source 1** (~2.2M entities in train, ~1.7M in test), accurately determine which entity or entities from **Source 2** (~5M entities) and **Source 3** (~5.3M entities) represent the exact same real-world entity — or correctly predict **no match (singleton)** if none exist.

### Core Constraints & Key Philosophy
* **Extreme Scale**: Matching $2.2 \times 10^6$ queries against $>10 \times 10^6$ candidates yields $>2 \times 10^{13}$ possible pairs. Direct pairwise comparison is impossible ($O(N \times M)$).
* **Target Metric**: **Macro $F_{0.5}$** per Source-1 entity. Because $\beta = 0.5$, **Precision is weighted 2× as heavily as Recall**. False positives (incorrect matches) penalize the score twice as heavily as false negatives (missed matches).
* **Architectural Strategy**: A high-efficiency two-stage architecture:
  1. **Candidate Retrieval (Blocking)** via sparse Character & Word TF-IDF to prune the search space by $99.999\%$.
  2. **Probabilistic Matching** via the classical **Fellegi-Sunter record linkage model** over 26 engineered pairwise similarity features, paired with **margin-based precision thresholding**.

---

## 2. End-to-End Pipeline Architecture

```
   Source 1 Query (2.2M)            Source 2 & Source 3 Database (10.3M)
           │                                          │
           ▼                                          ▼
   ┌────────────────────────────────────────────────────────┐
   │         Step 1: Multi-View Text Normalization          │
   │  - Lowercase, punctuation cleaning, legal suffix strip │
   │  - Postal code & street number extraction              │
   └───────────────────────────┬────────────────────────────┘
                               │
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │         Step 2: Candidate Retrieval / Blocking         │
   │  - Sparse Character 3-Gram & Word TF-IDF Indices       │
   │  - Top-K Candidate Retrieval (pruning from 10M to ~20) │
   └───────────────────────────┬────────────────────────────┘
                               │
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │     Step 3: Pairwise Feature Engineering (26 Feats)    │
   │  - Name edit distance, token-sort, rare token overlap  │
   │  - Address number overlap, postal agreement, IDF soft  │
   │  - Cross-field compatibility interactions              │
   └───────────────────────────┬────────────────────────────┘
                               │
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │     Step 4: Fellegi-Sunter Probabilistic Linkage       │
   │  - Estimate m(f) = P(f | Match) & u(f) = P(f | Non-Mat)│
   │  - Compute Log-Likelihood Ratio w = Σ log(m/u)         │
   └───────────────────────────┬────────────────────────────┘
                               │
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │     Step 5: F0.5 Optimization & Margin Thresholding    │
   │  - High precision cutoff (τ) to maximize F0.5          │
   │  - Margin check (Δ = score_1 - score_2) for ambiguity  │
   │  - Output: 0, 1, or multiple matches per S1 entity     │
   └────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Technical Components

### Step 1: Multi-View Normalization (`src/normalization.py`)
Raw names and addresses contain noisy variations. To make comparisons reliable, each record undergoes multi-view processing:
* **Canonical Cleaning**: Stripping corporate/legal designations (`Inc`, `LLC`, `Pvt Ltd`, `Corp`, `GmbH`, `SA`), unicode normalization, and standardizing whitespace.
* **Compact Representations**: Removing all spaces and non-alphanumerics for noise-resistant substring and edit comparisons.
* **Entity Specific Tokenization**: Extracting numeric tokens (building numbers, suite numbers) and postal codes separately. Address numbers are critical anchors that prevent false matches between distinct businesses on the same street.

### Step 2: Scalable Candidate Retrieval / Blocking (`src/tfidf_retrieval.py`)
To avoid comparing all pairs:
* Sub-linear search using sparse matrix multiplication over character $n$-grams (lengths 3–4) and token-level TF-IDF.
* For each Source-1 record, only the top-$K$ candidates (typically $K \in [10, 30]$) with highest cosine similarity are retrieved.
* This stage guarantees high **Candidate Recall** ($>90\%$) while discarding over $99.99\%$ of non-matching pairs.

### Step 3: 26 Pairwise Interaction Features (`src/pair_features.py`)
For each surviving candidate pair, a rich 26-dimensional similarity vector is computed:
1. **Name Signals (9 features)**:
   * Exact match flag, character Levenshtein ratio, token sort ratio, token Jaccard similarity.
   * **Soft TF-IDF & Rare Token Overlap**: Matches on rare, high-IDF words (e.g., unique brand names) are weighted far higher than common words (e.g., "Trading", "Global").
   * Relative length ratio.
2. **Address Signals (11 features)**:
   * String & token similarities, Levenshtein ratio.
   * **Number Agreement**: Jaccard similarity of all numeric tokens (building/suite numbers).
   * **Postal Code Agreement**: Tri-state logic (1.0 = match, 0.0 = conflict, 0.5 = missing).
3. **Country Signals (2 features)**:
   * Country exact match and missingness indicator.
4. **Cross-Field Interaction Features (4 features)**:
   * Non-linear indicator features such as `strong_name_strong_addr`, `strong_name_weak_addr`, `weak_name_strong_addr`, and `both_weak` to capture complementary agreement patterns.

### Step 4: Fellegi-Sunter Probabilistic Linkage (`src/fellegi_sunter.py`)
Instead of an opaque black-box, the matching decision is powered by the **Fellegi-Sunter theory of record linkage**:
* For each feature bin $b$, the model computes:
  $$m(b) = P(\text{feature in bin } b \mid \text{Match})$$
  $$u(b) = P(\text{feature in bin } b \mid \text{Non-Match})$$
* Using Laplace smoothing to prevent division by zero, the model computes the log-likelihood ratio for each candidate pair:
  $$w = \sum_{f=1}^{26} \log \left( \frac{m_f(b)}{u_f(b)} \right)$$
* **Interpretation**:
  * Positive weights indicate evidence in favor of a match.
  * Negative weights indicate evidence against a match.
  * High-weight pairs represent high-confidence matches.

### Step 5: Precision Calibration & Margin Thresholding (`src/threshold.py`)
* **Precision Weighting ($F_{0.5}$)**: Because false positives severely penalize $F_{0.5}$, threshold $\tau$ is chosen via grid search on validation data to maximize $F_{0.5}$ rather than standard $F_1$ or accuracy.
* **Margin Analysis ($\Delta$)**: When multiple candidates exceed threshold $\tau$, the margin between the top score $s_1$ and the runner-up $s_2$ is evaluated:
  $$\Delta = s_1 - s_2$$
  If $\Delta$ is large, the top candidate is accepted with high confidence. If $\Delta$ is small (ambiguous), conservative rules prevent emitting erroneous extra matches.
* **Singleton Support**: If no candidate exceeds threshold $\tau$, the query entity is marked as having no match.

---

## 4. Why This Methodology Wins

1. **Massive Efficiency**: Handles tens of millions of records within modest RAM (~16GB) without requiring GPUs or multi-node clusters.
2. **Extreme Precision**: Specifically tailored for the $F_{0.5}$ objective function, minimizing precision penalty.
3. **Interpretability**: Every match decision can be traced back to exact feature weights (e.g., why a match failed: postal code disagreement or low name token Jaccard).
4. **Open-Set Robustness**: The test set introduces countries unseen in training (e.g., France). By focusing on relative feature distributions (edit distances, character $n$-grams, number agreement) rather than country-specific memorization, the model generalizes gracefully to new domains and languages.
