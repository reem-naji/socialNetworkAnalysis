# Member 8 – Feature Engineering Report (Before-SNA vs. After-SNA)

## 1. Overview & Zero-Leakage Guarantee
This stage constructs leak-free **Before-SNA (Baseline)** and **After-SNA (Graph-Enriched)** feature tables for supervised Link Prediction on the Wikipedia Talk network (`wiki-Talk`), preparing balanced training (`931,336` pairs) and testing (`931,336` pairs) datasets for **Member 9 (Machine Learning & Evaluation)** and **Member 10 (Validation & Integration)**.

### Strict Zero-Leakage Protocol
- **Graph Source:** Every degree, centrality, and pairwise topological similarity feature is computed **strictly on `G_feature`** (`data/processed/member7/G_feature_edges.csv.gz` — `2,388,953` nodes, `3,725,346` edges, `1` connected component). Full-graph centrality tables from Member 5 are **never** used.
- **Community Source:** Community features use **strictly** Member 6's `G_feature`-only Leiden partition (`results/member6/node_communities_train.csv` — `325` communities, modularity `0.6957`). Full-graph communities are **never** used.
- **Runtime Audit:** Verified at runtime before feature extraction:
  - `G_feature ∩ train_pos = 0` (Pass)
  - `G_feature ∩ test_pos = 0` (Pass)
  - `NaN` / `Inf` values across all 41 features in train & test = `0` (Pass)

---

## 2. Feature Engineering Design

### 2.1 Before-SNA Baseline (`7` Non-Graph Features)
Represents tabular metadata available **without constructing any social network graph** (raw canonical Wikipedia user IDs `source < target`, which reflect approximate account-creation order):

| Feature | Definition | Rationale |
| :--- | :--- | :--- |
| `id_u`, `id_v` | Raw canonical user IDs (`source`, `target`) | Proxy for account tenure / registration era |
| `id_diff` | `\|target - source\|` | Temporal proximity of user registrations |
| `id_sum` | `source + target` | Combined account-era index |
| `id_ratio` | `source / (target + 1)` | Relative tenure ratio |
| `log_id_u`, `log_id_v` | `log1p(source)`, `log1p(target)` | Log-scaled IDs for linear models |

### 2.2 After-SNA Features (`34` Graph Features; `41` Total with Baseline)
Adds four families of Social Network Analysis (SNA) features computed exclusively on `G_feature`:

1. **Degree Centrality (`8` features):**
   - `deg_u`, `deg_v`, `deg_sum`, `deg_diff`, `deg_min`, `deg_max`, `log_deg_u`, `log_deg_v`
2. **Pairwise Topological Similarity (`7` features):**
   - `common_neighbors`: $|N(u) \cap N(v)|$
   - `jaccard`: $\frac{|N(u) \cap N(v)|}{|N(u) \cup N(v)|}$
   - `adamic_adar`: $\sum_{w \in N(u) \cap N(v)} \frac{1}{\log(\deg(w))}$
   - `resource_allocation`: $\sum_{w \in N(u) \cap N(v)} \frac{1}{\deg(w)}$
   - `preferential_attachment`: $\deg(u) \cdot \deg(v)$ and `log_pa` = $\log(1 + \text{PA})$
   - `cosine_similarity` (Salton index): $\frac{|N(u) \cap N(v)|}{\sqrt{\deg(u) \cdot \deg(v)}}$
3. **Community Structure (`5` features — Member 6 Leiden on `G_feature`):**
   - `same_community`: binary indicator `1` if `comm(u) == comm(v)` else `0`
   - `comm_size_u`, `comm_size_v`, `comm_size_min`, `comm_size_max`
4. **Global & Local Node Centralities (`14` features — `igraph` on `G_feature`):**
   - **PageRank:** `pagerank_u`, `pagerank_v`, `pagerank_sum`, `pagerank_diff`, `pagerank_prod`
   - **Local Clustering Coefficient (Transitivity):** `clustering_u`, `clustering_v`, `clustering_sum`, `clustering_diff`
   - **k-Core (Coreness):** `coreness_u`, `coreness_v`, `coreness_min`, `coreness_sum`, `coreness_diff` (`max coreness = 78`)

---

## 3. Computational Scalability
To process `2.39M` nodes and `1.86M` candidate pairs (`931,336` train + `931,336` test) without memory blowups:
- Node centralities were computed in C via `python-igraph` (`6.3s` total for degree, PageRank, local clustering, and k-core).
- Pairwise `common_neighbors`, `adamic_adar`, and `resource_allocation` were computed via batched SciPy CSR elementwise products (`adj[u_batch].multiply(adj[v_batch])`) followed by sparse-matrix-vector products (`12.1s` per split of `931,336` pairs).
- Total end-to-end runtime (including gzip compression of all 4 output datasets and plotting): **`171.62s`** (notebook run).

---

## 4. Key Statistical Findings & Diagnostic Visuals

### 4.1 Class Separability of Key SNA Features
![Feature Distributions](../../results/member8/feature_distributions.png)

| Feature | Group | Positive Mean | Negative Mean | Test ROC-AUC (Abs) |
| :--- | :---: | :---: | :---: | :---: |
| `preferential_attachment` / `log_pa` | After-SNA | `339,064.5` (`9.26`) | `7.50` (`0.99`) | **`0.9985`** |
| `pagerank_prod` | After-SNA | `4.86e-09` | `1.42e-13` | **`0.9983`** |
| `deg_sum` | After-SNA | `3,654.91` | `6.10` | **`0.9977`** |
| `coreness_sum` | After-SNA | `76.17` | `3.13` | **`0.9967`** |
| `id_u` / `log_id_u` | Before-SNA | `14,695.1` (`8.31`) | `796,937.2` (`13.19`) | **`0.9884`** |
| `clustering_u` | After-SNA | `0.0103` | `0.0269` | **`0.9183`** |
| `adamic_adar` | After-SNA | `0.7490` | `0.000324` | **`0.7483`** |
| `common_neighbors` | After-SNA | `4.2487` | `0.003073` | **`0.7481`** |
| `jaccard` | After-SNA | `0.00371` | `0.00164` | **`0.7469`** |
| `same_community` | After-SNA | **`22.50%`** | **`2.18%`** | **`0.6017`** |

### 4.2 Univariate Predictive Power (Before-SNA vs. After-SNA)
![Univariate AUC Comparison](../../results/member8/univariate_auc_comparison.png)

**Key Analytical Insights for Members 9 & 10:**
1. **Why Before-SNA (`id_u`) is non-trivial (`0.9884` AUC):** Wikipedia user IDs correlate with registration era, and early/veteran editors & bots participate in far more talk-page interactions than newer single-edit accounts.
2. **Why After-SNA outperforms Before-SNA:** Graph-derived features (`log_pa = 0.9985`, `pagerank_prod = 0.9983`, `deg_sum = 0.9977`, `coreness_sum = 0.9967`) capture direct structural prominence and neighborhood affinity. Positive edges average **`4.25`** common neighbors vs. **`0.0031`** for negative pairs (**~1,380× higher**), and **`22.50%`** of positive pairs belong to the same Leiden community vs. **`2.18%`** of negative pairs (**10.3× enrichment**).
3. **Sparsity & Uniform Negative Sampling Effect:** Roughly half of positive edges have `0` common neighbors in the 80% sparse `G_feature` graph (capping standalone CN/AA/Jaccard AUC near `0.75`), while degree/PA/PageRank strongly separate hub-involved positive edges from uniformly sampled low-degree negatives. Combining local neighborhood similarity, community structure, and node centralities in ML models (Member 9) provides complementary signal.
4. **Canonical Ordering Nuance (`u < v`):** Because Member 7 canonicalizes undirected pairs as `source < target` and smaller Wikipedia user IDs correspond to older, higher-degree hubs, ordered per-node features (`deg_u` `0.9965` vs. `deg_v` `0.8668`; `pagerank_u` `0.9962` vs. `pagerank_v` `0.8439`; `coreness_u` `0.9950` vs. `coreness_v` `0.8655`) implicitly encode ID ordering even inside the 34-feature Graph-Only subset. Member 9 can optionally include a strictly permutation-invariant (symmetric-only) ablation for completeness.

### 4.3 Feature Correlation & Multicollinearity
![Spearman Correlation Heatmap](../../results/member8/feature_correlation_heatmap.png)

- Neighborhood-overlap metrics (`common_neighbors`, `jaccard`, `adamic_adar`, `resource_allocation`, `cosine_similarity`) exhibit high Spearman correlation ($\rho \in [0.98, 1.00]$).
- Degree and centrality summaries (`deg_sum` vs. `pagerank_sum`, $\rho = 0.98$; `deg_min` vs. `coreness_min`, $\rho = 1.00$) are also strongly collinear.
- **Recommendation for Member 9:** Apply `StandardScaler` + L2 regularization for Logistic Regression, and evaluate permutation importance alongside Gini importance for Random Forest / Gradient Boosting.

---

## 5. Downstream Handoff & Reproducibility (Members 9 & 10)

### 5.1 Output Files
| File | Rows | Columns | Size | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `data/processed/member8/train_before_sna.csv.gz` | `931,336` | `10` (`source`, `target`, `label` + 7 features) | `25.45 MB` | Before-SNA training set (Member 9) |
| `data/processed/member8/test_before_sna.csv.gz` | `931,336` | `10` (`source`, `target`, `label` + 7 features) | `25.46 MB` | Before-SNA test set (Members 9 & 10) |
| `data/processed/member8/train_after_sna.csv.gz` | `931,336` | `44` (`source`, `target`, `label` + 41 features) | `78.85 MB` | After-SNA training set (Member 9) |
| `data/processed/member8/test_after_sna.csv.gz` | `931,336` | `44` (`source`, `target`, `label` + 41 features) | `78.86 MB` | After-SNA test set (Members 9 & 10) |
| `results/member8/feature_summary.json` | — | JSON | `<0.01 MB` | Canonical feature lists, leakage checks, runtime |
| `results/member8/feature_statistics.csv` | `41` | `12` | `0.01 MB` | Full per-feature statistics & univariate AUCs |

> **Important for Member 9:** Always drop the identifier columns `["source", "target", "label"]` before fitting models (`source` and `target` are retained strictly for Member 10's FP/FN error analysis and edge auditing). Use the canonical feature lists in `results/member8/feature_summary.json` to evaluate all three feature sets: **Before-SNA (`7` `before_sna_features`)**, **Graph-Only (`34` `after_sna_only_features`)**, and **Combined (`41` `after_sna_features`)** (plus an optional strictly symmetric ablation excluding `_u`/`_v` features).

### 5.2 Notebook & CLI Reproducibility
- **Narrative Notebook:** `src/member8/member8_feature_engineering.ipynb` (9 report-aligned sections with saved outputs, DataFrame previews, and inline plots).
- **CLI Script (for Member 10 multi-seed sensitivity runs):**
  ```bash
  python src/member8/member8_feature_engineering.py
  ```
  Supports `--member7-dir`, `--community-file`, `--output-dir`, `--results-dir`, and `--batch-size`.
